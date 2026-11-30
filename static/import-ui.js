const button=document.getElementById('importModelButton');
const dialog=document.createElement('dialog');dialog.id='modelImportDialog';
dialog.innerHTML=`<button type="button" id="closeImport" class="quiet">关闭</button><h2>导入自己的 PyTorch 模型源码</h2><p>首次指定源码和构建入口，之后可反复上传照片拆解。源码将复制到本工作台，模型构建在独立进程执行。</p>
<form id="importForm"><label class="field">模型名称<input name="name" placeholder="例如：我的 ResNet 改进版" required></label>
<label class="field">源码目录<div class="importPath"><input name="source" placeholder="选择含模型 .py 文件的目录" required><button type="button" data-pick="source">浏览目录</button></div></label>
<button type="button" id="scanEntries">扫描可用函数 / 类</button><label class="field">入口文件或模块 : 构建函数或类<input name="entry" list="entrySuggestions" placeholder="model.py:build_model 或 models.resnet:ResNet" required><datalist id="entrySuggestions"></datalist></label>
<label class="field">构建参数（JSON）<textarea name="kwargs" rows="2">{}</textarea></label>
<label class="field">加载方式<select name="loader"><option value="state_dict">PyTorch 构建入口 + state_dict 权重</option><option value="factory">专用工厂 / 适配器自行加载</option><option value="ultralytics">该源码中的 Ultralytics YOLO</option></select></label>
<label class="field">权重文件（可选；不填则使用构建入口的初始权重）<div class="importPath"><input name="weights" placeholder=".pt / .pth / .safetensors"><button type="button" data-pick="weights">浏览文件</button></div></label>
<label class="field">checkpoint 中的参数键（可选）<input name="checkpoint_key" placeholder="例如 model、state_dict、ema.module；纯 state_dict 留空"></label>
<label class="check"><input type="checkbox" name="factory_handles_weights"> 将 weights_path 传给构建函数，由该函数加载权重</label>
<div class="row"><label class="field">照片缩放<select name="resize"><option value="letterbox">等比缩放并补边</option><option value="stretch">直接缩放到正方形</option></select></label><label class="field">RGB 均值<input name="mean" value="0,0,0"></label></div>
<label class="field">RGB 标准差<input name="std" value="1,1,1"></label>
<details><summary>专用环境与复杂模型</summary><label class="field">Python 解释器（可选）<div class="importPath"><input name="python" placeholder="默认使用随包环境"><button type="button" data-pick="python">浏览文件</button></div></label><p>构建入口返回 nn.Module，接受 [1,3,H,W] 输入；多输入、特殊预处理或框架对象请参考 examples/custom-model 和 docs/ADAPTERS.md。复杂仓库可能需要额外依赖。源码应为你信任的项目。</p></details>
<label class="check"><input name="trusted" type="checkbox" required> 我信任此源码与权重，同意在本机执行构建入口</label>
<button type="submit" class="primary">保存到模型库</button><p id="importStatus" role="status"></p></form>`;
document.body.append(dialog);
const form=dialog.querySelector('form'),status=dialog.querySelector('#importStatus');
button.onclick=()=>dialog.showModal();dialog.querySelector('#closeImport').onclick=()=>dialog.close();
async function request(url,body){const response=await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});const result=await response.json();if(!response.ok)throw Error(result.error||response.status);return result;}
dialog.querySelectorAll('[data-pick]').forEach(b=>b.onclick=async()=>{try{const result=await request('/api/pick-path',{kind:b.dataset.pick==='source'?'directory':'file'});if(result.path)form.elements[b.dataset.pick].value=result.path;}catch(e){status.textContent=e.message;}});
dialog.querySelector('#scanEntries').onclick=async()=>{try{status.textContent='正在扫描源码（不导入、不执行）…';const result=await request('/api/scan-source',{source:form.elements.source.value});const list=dialog.querySelector('datalist');list.replaceChildren();for(const item of result.entries){const option=document.createElement('option');option.value=item.entry;option.label=item.kind;list.append(option);}status.textContent=`找到 ${result.entries.length} 个候选入口。请选择负责构建模型的类 / 函数，不能随意选择训练或推理主函数。`;}catch(e){status.textContent=e.message;}};
form.onsubmit=async event=>{event.preventDefault();const submit=form.querySelector('[type=submit]');submit.disabled=true;try{const fields=new FormData(form),data=Object.fromEntries(fields);data.kwargs=JSON.parse(data.kwargs);data.trusted=form.elements.trusted.checked;data.factory_handles_weights=form.elements.factory_handles_weights.checked;data.preprocess={resize:data.resize,mean:data.mean.split(',').map(Number),std:data.std.split(',').map(Number)};status.textContent='正在复制源码与权重…';const result=await request('/api/import-model',data);window.dispatchEvent(new CustomEvent('model-imported',{detail:result}));dialog.close();}catch(e){status.textContent=e.message;}finally{submit.disabled=false;}};
