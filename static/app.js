import { buildOutputNotes } from './output-notes.mjs';
const $=id=>document.getElementById(id);
let trace=null,runId=null,current=0,outputIndex=0,photo=null,visible=[],timer=null,fullSource=false;
let modelCatalog=[];
const fmtBytes=n=>n>=1024**3?(n/1024**3).toFixed(2)+' GiB':n>=1024**2?(n/1024**2).toFixed(1)+' MiB':(n/1024).toFixed(0)+' KiB';
const escapeHTML=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const shape=a=>a.map(v=>v.shape.join(' × ')).join(' | ');
const base=()=>'/runs/'+runId+'/';
async function api(url,options){const r=await fetch(url,options);const v=await r.json();if(!r.ok)throw Error(v.error||r.statusText);return v;}
function status(s,error=false){$('status').textContent=s;$('status').style.color=error?'#ff9e9e':'';}
function stopPlay(){if(timer)clearInterval(timer);timer=null;$('play').textContent='播放';}
async function chooseFile(file){
 if(!file)return;
 if(!file.type.startsWith('image/'))return status('请选择图片文件。',true);
 if(file.size>20*1024**2)return status('图片不能超过 20 MiB。',true);
 const reader=new FileReader();reader.onload=()=>{photo={image:reader.result,filename:file.name};$('uploadPreview').src=reader.result;$('uploadPreview').hidden=false;$('uploadLabel').textContent=file.name;status('照片已就绪。开始拆解会创建新的实验记录。');};reader.readAsDataURL(file);
}
$('upload').addEventListener('change',e=>{chooseFile(e.target.files[0]);e.target.value='';});
for(const name of ['dragenter','dragover'])$('dropzone').addEventListener(name,e=>{e.preventDefault();$('dropzone').classList.add('drag');});
for(const name of ['dragleave','drop'])$('dropzone').addEventListener(name,e=>{e.preventDefault();$('dropzone').classList.remove('drag');if(name==='drop')chooseFile(e.dataTransfer.files[0]);});
$('model').onchange=()=>{
 const selected=modelCatalog.find(m=>m.id===$('model').value);
 $('customField').hidden=$('model').value!=='custom';
 if($('model').value==='vit-demo')$('size').value='224';
 $('modelHelp').textContent=selected?.source?`源码：${selected.source}${selected.config?'\n配置：'+selected.config:''}`:'本地 YOLO 路径；指定 DCNv2 项目内的文件会自动使用修改版源码。';
};
$('runButton').onclick=async()=>{
 if(!photo)return status('请先选择你自己的照片。',true);
 stopPlay();$('runButton').disabled=true;
 try{
  const body={...photo,model:$('model').value,custom:$('custom').value,size:Number($('size').value),note:$('note').value,functional:$('functional').checked};
  if(body.model==='custom'&&!body.custom.trim())throw Error('请填写本地模型文件的完整路径。');
  status('正在载入模型、逐步计算并保存特征…');
  const job=await api('/api/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  while(true){
   await new Promise(resolve=>setTimeout(resolve,1200));
   const state=await api('/api/status/'+job.id);
   if(state.status==='error')throw Error(state.error);
   if(state.status==='complete'){await loadRun(job.id);status('实验已保存。可以重新选择照片，继续创建下一个实验。');break;}
   status(`正在计算并保存 · 已捕获 ${state.events||0} 个事件${state.bytes?' · '+fmtBytes(state.bytes):''}。`);
  }
 }catch(e){status(e.message,true);}finally{$('runButton').disabled=false;refreshHistory();}
};
async function refreshHistory(){
 try{const list=await api('/api/history');$('historyCount').textContent=list.length;$('history').replaceChildren();
  if(!list.length)$('history').innerHTML='<div class="emptySmall">还没有实验，上传照片开始。</div>';
  list.forEach(m=>{let b=document.createElement('button');b.innerHTML=`<b>${escapeHTML(m.name)}</b><div>${escapeHTML(m.filename)}</div><small>${escapeHTML(m.created?.slice(0,19).replace('T',' '))} · ${m.event_count} 事件 · ${fmtBytes(m.bytes)}</small><small>${escapeHTML(m.note||m.run_id)}</small>`;b.onclick=()=>loadRun(m.run_id).catch(e=>status(e.message,true));$('history').append(b);});
  return list;
 }catch(e){status(e.message,true);return [];}
}
async function loadRun(id){
 stopPlay();const data=await api('/runs/'+id+'/trace.json');trace=data;runId=id;
 $('runTitle').textContent=trace.meta.name+' / 逐层拆解';$('runMeta').textContent=`${trace.meta.filename} · ${trace.meta.input_size} × ${trace.meta.input_size} · ${trace.meta.mode} · ${trace.meta.trained===false?'未训练 / 随机初始化 · ':''}${trace.meta.source_profile||''} · ${trace.meta.created.slice(0,19).replace('T',' ')}`;
 $('metricModel').textContent=trace.meta.name.length>18?trace.meta.name.slice(0,18)+'…':trace.meta.name;
 $('metricParams').textContent=(trace.meta.parameters/1e6).toFixed(3)+' M';$('metricEvents').textContent=trace.meta.event_count;$('metricBytes').textContent=fmtBytes(trace.meta.bytes);
 $('export').hidden=false;$('export').href='/api/export/'+id;$('export').setAttribute('download',id+'.zip');
 $('reportLink').hidden=false;$('reportLink').href=base()+'report.md';$('reportLink').target='_blank';
 $('welcome').hidden=true;$('inspector').hidden=false;
 if(['transformer','dfine','generic'].includes(trace.meta.family))$('depth').value='module';else $('depth').value='top';
 renderTree();renderGraph();showEvent(visible[0]?.id??0);showSide('tree');
}
function filterEvents(){
 if(!trace)return [];
 const d=$('depth').value,q=$('search').value.trim().toLowerCase();
 return trace.events.filter(e=>{
  let yes=true;
  if(d==='top')yes=e.category==='module'&&(/^model\.\d+$/.test(e.path)||(['transformer','dfine','generic'].includes(trace.meta.family)&&e.path.split('.').length===1&&e.path!=='$model'));
  if(d==='module')yes=e.category==='module';
  if(d==='leaf')yes=e.category==='module'&&!trace.architecture.some(a=>a.path.startsWith(e.path+'.'));
  if(d==='ops')yes=e.category==='operation';
  return yes&&(!q||[e.path,e.type,e.explanation.title,e.explanation.detail].join(' ').toLowerCase().includes(q));
 });
}
function renderTree(){
 visible=filterEvents();$('tree').replaceChildren();
 $('moduleNavigatorTitle').textContent=trace?`${$('depth').selectedOptions[0].textContent.split(' · ')[0]} · ${visible.length} 个${$('depth').value==='top'?'模块':'事件'}`:'展开模型，逐层查看';
 if(!visible.length){$('tree').innerHTML='<div class="emptySmall">没有匹配事件</div>';return;}
 const fragment=document.createDocumentFragment();
 for(const e of visible){const b=document.createElement('button');b.className='treeItem'+(e.id===current?' active':'');b.dataset.event=e.id;
 b.style.paddingLeft=(9+Math.min(e.path.split('.').length-1,6)*5)+'px';b.innerHTML=`<span class="seq">${String(e.id).padStart(3,'0')}</span><span class="itemType">${escapeHTML(e.type)}</span><small>${escapeHTML(e.path)}${e.call>1?' · #'+e.call:''}</small><small>${escapeHTML(shape(e.outputs))}</small>`;b.onclick=()=>{stopPlay();showEvent(e.id);};fragment.append(b);}
 $('tree').append(fragment);
}
$('depth').onchange=()=>{stopPlay();renderTree();if(visible.length)showEvent(visible[0].id);};$('search').oninput=renderTree;
function showEvent(id){
 if(!trace||!trace.events[id])return;
 current=id;outputIndex=0;const e=trace.events[id];
 $('eventBadge').textContent=`${e.category==='operation'?'FUNCTION':'MODULE'} · #${String(e.id).padStart(3,'0')} · 调用 ${e.call}`;
 $('eventTitle').textContent=e.type+' · '+e.explanation.title;$('eventPath').textContent=e.path;
 $('inputShape').textContent=shape(e.inputs)||'—';$('outputShape').textContent=shape(e.outputs);
 $('explainTitle').textContent=e.explanation.title;$('explainText').textContent=e.explanation.detail;$('formula').textContent=e.explanation.formula;
 $('attrs').innerHTML=Object.entries(e.explanation.attributes).map(([k,v])=>`<span>${escapeHTML(k)} = ${escapeHTML(JSON.stringify(v))}</span>`).join('');
 $('outputSelect').replaceChildren();e.outputs.forEach((o,i)=>{const opt=document.createElement('option');opt.value=i;opt.textContent=o.name+' ['+o.shape.join('×')+']';$('outputSelect').append(opt);});
 $('parents').replaceChildren();for(const pid of e.parents){const p=trace.events[pid];if(!p)continue;let b=document.createElement('button');b.textContent=`#${pid} ${p.path}`;b.onclick=()=>showEvent(pid);$('parents').append(b);}
 if(!e.parents.length)$('parents').textContent='模型输入或未记录的运算来源。';
 document.querySelectorAll('.treeItem.active').forEach(b=>b.classList.remove('active'));const active=$('tree').querySelector(`[data-event="${id}"]`);if(active){
  active.classList.add('active');
  const list=$('tree'),top=active.getBoundingClientRect().top-list.getBoundingClientRect().top+list.scrollTop;
  if(top<list.scrollTop)list.scrollTop=top;
  else if(top+active.offsetHeight>list.scrollTop+list.clientHeight)list.scrollTop=top+active.offsetHeight-list.clientHeight;
 }
 updateFeature();updateBefore();renderSource();
}
function updateFeature(){
 const e=trace.events[current],o=e.outputs[outputIndex];
 let channel=Math.max(0,Math.min(Number($('channel').value)||0,o.planes-1));$('channel').value=channel;$('channel').max=o.planes-1;
 const mode=$('visualMode').value;$('channel').hidden=mode!=='channel';
 const url=mode==='channel'?`/api/channel/${runId}?event=${current}&output=${outputIndex}&channel=${channel}`:base()+(mode==='grid'?o.mosaic:o.image);
 $('featureImage').src=url;$('downloadImage').href=url;$('downloadImage').setAttribute('download',`event-${current}-${mode}.png`);$('downloadTensor').href=base()+o.raw+'?download=1';
 const label={spatial:'空间特征 BCHW',tokens:'Token 重排至 patch 网格',matrix:'张量矩阵 / 切片（不是原图坐标）'}[o.layout];
 $('featureCaption').textContent=`${label} · ${o.dtype} · ${o.planes} 个可视平面 · ${fmtBytes(o.bytes)}${o.nonfinite?' · 非有限值 '+o.nonfinite:''}`;
 const s=o.stats,n=v=>Number(v??0).toPrecision(4);
 $('stats').innerHTML=[['最小值',n(s.min)],['最大值',n(s.max)],['均值',n(s.mean)],['标准差',n(s.std)],['零值占比',((s.zero_ratio||0)*100).toFixed(2)+'%']].map(([k,v])=>`<div><small>${k}</small><b>${v}</b></div>`).join('');
 renderOutputReading(e,o);
}
function renderOutputReading(event,output){
 const notes=buildOutputNotes(event,output,trace.meta),source=event.source||{};
 $('outputPurpose').textContent=notes.purpose;
 $('outputDisplay').textContent=notes.display;
 $('outputSteps').replaceChildren();
 notes.steps.forEach(text=>{const item=document.createElement('li');item.textContent=text;$('outputSteps').append(item);});
 $('outputFacts').replaceChildren();
 notes.facts.forEach(text=>{const item=document.createElement('li');item.textContent=text;$('outputFacts').append(item);});
 $('outputCodeMethod').textContent=event.category==='operation'?`${event.type} 所属方法 · ${source.method||'底层运算'}`:source.method||event.type;
 $('outputCodeLocation').textContent=`${source.file||'底层运行库'}${source.line?':'+source.line:''}${event.callsite?.line?' · 本次函数调用行 '+event.callsite.line:''} · 当前选择：${output.name}`;
 const code=source.code||'源码由底层运行库实现。',first=source.line||0;
 $('outputCode').innerHTML=code.split('\n').map((line,i)=>`<span class="line${first&&first+i===event.callsite?.line?' hit':''}"><span class="lineno">${first?first+i:''}</span>${escapeHTML(line)}</span>`).join('');
}
function updateBefore(){
 if(!trace)return;const e=trace.events[current],mode=$('compare').value;
 if(mode==='original'||mode==='input'){
  $('beforeImage').src=base()+(mode==='original'?'original.png':'input.png');$('beforeLabel').textContent=mode==='original'?'原始照片':'模型输入';
  $('beforeCaption').textContent=mode==='original'?trace.meta.filename:trace.meta.preprocessing.method;return;
 }
 let p=mode==='parent'?trace.events[e.parents[0]]:trace.events[Math.max(0,current-1)];
 if(p){$('beforeImage').src=base()+p.outputs[0].image;$('beforeLabel').textContent=mode==='parent'?'首个记录来源':'上一完成事件';$('beforeCaption').textContent=`#${p.id} ${p.path} · ${shape(p.outputs)}${e.parents.length>1&&mode==='parent'?' · 有多个输入，全部来源见下方':''}`;}
 else{$('beforeImage').src=base()+'input.png';$('beforeLabel').textContent='模型输入';$('beforeCaption').textContent='该输入没有对应的已记录来源事件。';}
}
function renderSource(){
 if(!trace)return;const e=trace.events[current],s=e.source;
 $('sourceHint').textContent=e.category==='operation'?'此运算所属模块的 forward；调用行见下方。':'本机实际执行方法：'+s.method;
 $('sourceLocation').textContent=`${s.file||'PyTorch 底层实现'}${s.line?':'+s.line:''}${e.callsite?.line?'\n运算调用行：'+e.callsite.file+':'+e.callsite.line:''}`;
 const code=fullSource?s.class_code||s.code:s.code;const first=fullSource?null:s.line;
 $('sourceCode').innerHTML=code.split('\n').map((line,i)=>`<span class="line${first&&first+i===e.callsite?.line?' hit':''}"><span class="lineno">${first?first+i:''}</span>${escapeHTML(line)}</span>`).join('');
 $('sourceTip').textContent=e.category==='operation'?'已捕获此函数真实输出；完整类可查看初始化参数和其它方法。这里不包含未记录的每一个底层操作。':s.method?.startsWith('C2f.')?'此模块继承 C2f.forward。点击“完整类定义”查看 C3k2 如何选择内部块；不要把子类名字误当成独立 forward。':'当前输出立即复制并保存。父节点是完整模块返回值，子节点是内部计算结果，它们不一定是一条线性链。';
}
$('forwardTab').onclick=()=>{fullSource=false;$('forwardTab').classList.add('active');$('classTab').classList.remove('active');renderSource();};
$('classTab').onclick=()=>{fullSource=true;$('classTab').classList.add('active');$('forwardTab').classList.remove('active');renderSource();};
$('outputSelect').onchange=()=>{outputIndex=Number($('outputSelect').value);$('channel').value=0;updateFeature();};
$('visualMode').onchange=()=>trace&&updateFeature();$('channel').onchange=()=>trace&&updateFeature();$('compare').onchange=updateBefore;
function step(delta){if(!trace||!visible.length)return;let index=visible.findIndex(e=>e.id===current);if(index<0)index=0;const next=index+delta;if(next<0||next>=visible.length){stopPlay();return;}showEvent(visible[next].id);}
$('prev').onclick=()=>{stopPlay();step(-1);};$('next').onclick=()=>{stopPlay();step(1);};$('play').onclick=()=>{if(timer){stopPlay();return;}$('play').textContent='暂停';timer=setInterval(()=>step(1),1500);};
function showSide(which){$('tree').hidden=which!=='tree';$('treeTools').hidden=which!=='tree';$('history').hidden=which!=='history';$('treeTab').classList.toggle('active',which==='tree');$('historyTab').classList.toggle('active',which==='history');}
$('treeTab').onclick=()=>showSide('tree');$('historyTab').onclick=()=>{refreshHistory();showSide('history');};
$('expandModules').onclick=()=>{
 const expanded=$('moduleNavigator').classList.toggle('expanded');
 $('expandModules').textContent=expanded?'恢复标准大小':'放大模块区';
 $('expandModules').setAttribute('aria-pressed',String(expanded));
};
function setView(id){document.querySelectorAll('.view').forEach(v=>v.hidden=v.id!==id);document.querySelectorAll('.mainTabs button').forEach(b=>b.classList.toggle('active',b.dataset.view===id));}
document.querySelectorAll('.mainTabs button').forEach(b=>b.onclick=()=>setView(b.dataset.view));
function renderGraph(){
 if(trace?.meta.family==='dfine'){renderDfineGraph();return;}
 if(trace?.meta.family==='generic'){
  $('graphCanvas').replaceChildren();
  const text=document.createElement('p');text.textContent='以下按实际模块层次列出入口子模块；输入输出依赖见每个事件的张量来源。';$('graphCanvas').append(text);
  trace.events.filter(e=>e.category==='module'&&e.path!=='$model'&&!e.path.includes('.')).forEach(e=>{
   const button=document.createElement('button');button.textContent=e.path+' · '+e.type+' · '+shape(e.outputs);button.onclick=()=>{showEvent(e.id);setView('inspect');};$('graphCanvas').append(button);
  });return;
 }
 if(!trace)return;const top=trace.events.filter(e=>e.category==='module'&&/^model\.\d+$/.test(e.path));
 if(!top.length){$('graphCanvas').textContent='当前模型不是 YOLO 路由结构。请在模块层查看 patch_embed、blocks、attention、norm；完整轨迹可查看真实 token 运算。';return;}
 const w=550,h=top.length*82+30;let nodes='',edges='';
 top.forEach((e,i)=>{const x=155,y=15+i*82;const module=trace.architecture.find(a=>a.path===e.path);const from=Array.isArray(module?.from)?module.from:[module?.from];
  from.forEach((f,ix)=>{if(f===undefined||f===null)return;const src=f<0?i+f:f;if(src<0||src>=top.length)return;const sy=15+src*82+54,ty=y;if(src===i-1)edges+=`<path class="graphEdge" d="M275 ${sy}V${ty}"/>`;else{let route=45+(src%6)*15;edges+=`<path class="graphEdge" d="M155 ${sy-27} H${route} V${ty+27} H155"/><text x="${route+3}" y="${ty+20}" fill="#8298b3" font-size="10">${src}</text>`;}});
  nodes+=`<g class="graphNode" data-id="${e.id}"><rect x="${x}" y="${y}" width="300" height="55" rx="7"/><text x="${x+13}" y="${y+22}">${i} · ${escapeHTML(e.type)}</text><text x="${x+13}" y="${y+42}" style="fill:#91a8bf;font-size:11px">${escapeHTML(shape(e.outputs))}</text></g>`;
 });
 $('graphCanvas').innerHTML=`<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" role="img" aria-label="YOLO 主模块与 from 连接">${edges}${nodes}</svg>`;
 $('graphCanvas').querySelectorAll('[data-id]').forEach(n=>n.onclick=()=>{showEvent(Number(n.dataset.id));setView('inspect');});
}
function renderDfineGraph(){
 const groups=[['backbone','HGNetv2 · 入口与分层聚合'],['encoder','HybridEncoder · 注意力 / FPN / PAN'],['decoder','DFINETransformer · 查询与分布细化'],['postprocessor','项目后处理 · 边框与类别']];
 $('graphCanvas').replaceChildren();
 for(const [path,title] of groups){
  const section=document.createElement('section');section.className='dfineGraphGroup';
  const heading=document.createElement('h3');heading.textContent=title;section.append(heading);
  const events=trace.events.filter(e=>e.category==='module'&&(e.path===path||e.path.startsWith(path+'.'))&&
   (e.path===path||['StemBlock','HG_Stage','HG_Block','TransformerEncoderLayer','RepNCSPELAN4','DFINETransformer','TransformerDecoderLayer','MSDeformableAttention','Integral','LQE','Gate'].includes(e.type)));
  events.forEach(e=>{const button=document.createElement('button');button.innerHTML=`<b>${escapeHTML(e.path)} · ${escapeHTML(e.type)}</b><small>${escapeHTML(shape(e.outputs))} · 调用 ${e.call}</small>`;button.onclick=()=>{showEvent(e.id);setView('inspect');};section.append(button);});
  $('graphCanvas').append(section);
 }
 const note=document.createElement('p');note.textContent='总流程由真实 DFINE.forward 确认：backbone → encoder → decoder；postprocessor 在原始预测之后由工作台单独调用。组内为模块层次索引，不表示每两个相邻按钮之间都有直接数据连接。';$('graphCanvas').append(note);
}
$('guideButton').onclick=()=>$('guide').showModal();$('closeGuide').onclick=()=>$('guide').close();
document.addEventListener('keydown',e=>{if(['INPUT','SELECT','TEXTAREA'].includes(document.activeElement.tagName)||$('guide').open)return;if(e.key==='ArrowRight'){stopPlay();step(1);}if(e.key==='ArrowLeft'){stopPlay();step(-1);}});
window.addEventListener('model-imported',async e=>{
 const config=await api('/api/config');modelCatalog=config.models;$('model').replaceChildren();
 for(const m of modelCatalog){const option=document.createElement('option');option.value=m.id;option.textContent=m.name;option.disabled=!m.available;$('model').append(option);}
 $('model').value=e.detail.id;$('model').onchange();status('源码已导入。上传照片后点击开始逐层拆解。');
});
async function init(){
 try{const config=await api('/api/config');modelCatalog=config.models;for(const m of config.models){const o=document.createElement('option');o.value=m.id;o.textContent=m.name+(m.available?'':'（未找到权重或环境）');o.disabled=!m.available;$('model').append(o);}$('model').onchange();const [lesson,customGuide]=await Promise.all([fetch('/lesson.html'),fetch('/project-guides.html')]);$('lesson').innerHTML=(customGuide.ok?await customGuide.text():'')+await lesson.text();const list=await refreshHistory();if(list.length)await loadRun(list[0].run_id);}catch(e){status('连接失败：'+e.message,true);}
}
init();
