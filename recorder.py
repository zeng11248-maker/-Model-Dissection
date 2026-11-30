"""Forward hooks plus selected ATen operations; no edits to model source."""
import contextlib
import datetime
import hashlib
import inspect
import json
import re
import time
import weakref
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils._python_dispatch import TorchDispatchMode
from explanations import explain, source_of

def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str, allow_nan=False), encoding='utf-8')

def tensors(value, prefix='output'):
    if isinstance(value, torch.Tensor):
        yield prefix, value
    elif isinstance(value, dict):
        for k,v in value.items():
            yield from tensors(v, f'{prefix}.{k}')
    elif isinstance(value, (list,tuple)):
        for i,v in enumerate(value):
            yield from tensors(v, f'{prefix}[{i}]')

def shapes(value):
    return [{'name':n,'shape':list(t.shape),'dtype':str(t.dtype)} for n,t in tensors(value, 'input')]

def normalize(a):
    a = np.nan_to_num(a.astype(np.float32), nan=0, posinf=0, neginf=0)
    lo,hi = np.percentile(a,[1,99]) if a.size else (0,0)
    return np.clip((a-lo)/(hi-lo),0,1) if hi>lo else np.zeros_like(a)

def color(a):
    a = normalize(a)
    stops=np.array([[13,20,38],[30,64,133],[21,159,170],[131,220,119],[255,225,107]],np.float32)
    p=a*4; low=np.minimum(p.astype(int),3); f=(p-low)[...,None]
    return (stops[low]*(1-f)+stops[low+1]*f).astype(np.uint8)

def planes(a, layout, grid):
    if not a.size:
        return np.zeros((1,1,1), np.float32)
    if layout == 'spatial':
        return a[0].reshape(-1,*a.shape[-2:])
    if layout == 'tokens':
        return a[0].T.reshape(a.shape[-1],*grid)
    if a.ndim>=2:
        return a.reshape(-1,*a.shape[-2:])[:256]
    return a.reshape(1,1,-1)

def render_array(a, path, layout='matrix', grid=None, mode='mean', channel=0):
    p=planes(a,layout,grid)
    if mode=='grid':
        count=min(16,len(p)); cell=120
        im=Image.new('RGB',(4*cell,4*cell),(13,20,38)); draw=ImageDraw.Draw(im)
        for i in range(count):
            tile=Image.fromarray(color(p[i])).resize((cell-4,cell-20),Image.Resampling.NEAREST)
            x,y=(i%4)*cell,(i//4)*cell
            im.paste(tile,(x,y)); draw.text((x+4,y+cell-18),f'ch {i}', fill='white')
    else:
        matrix=p[max(0,min(channel,len(p)-1))] if mode=='channel' else np.mean(p.astype(np.float32),axis=0)
        im=Image.fromarray(color(matrix))
        im.thumbnail((720,720))
        if max(im.size)<400:
            scale=max(1,400//max(im.size)); im=im.resize((im.width*scale,im.height*scale),Image.Resampling.NEAREST)
    im.save(path)

class FunctionalRecorder(TorchDispatchMode):
    selected={'add','add_','cat','split','split_with_sizes','bmm','mm','_softmax','sigmoid','topk',
              'deform_conv2d','grid_sampler_2d','_scaled_dot_product_flash_attention_for_cpu'}
    def __init__(self, recorder):
        super().__init__(); self.r=recorder
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs=kwargs or {}
        op=func._schema.name.split('::')[-1]
        # Keep input producers before inplace ops overwrite tensor identities.
        parents=self.r.parents(args)
        out=func(*args,**kwargs)
        if self.r.stack and (op in self.selected or (op=='slice' and self.r.stack[-1]['type']=='DCNv2Conv')):
            owner=self.r.stack[-1]
            callsite={}
            frame=inspect.currentframe().f_back
            for _ in range(30):
                if frame is None: break
                filename=frame.f_code.co_filename
                if self.r.is_project_source(filename):
                    callsite={'file':filename,'line':frame.f_lineno}; break
                frame=frame.f_back
            op_source=owner['source']
            if frame is not None and callsite and callsite['file']!=op_source.get('file'):
                try:
                    lines,line=inspect.getsourcelines(frame.f_code)
                    op_source={'file':callsite['file'],'line':line,'code':''.join(lines),
                        'class_code':'','method':frame.f_code.co_qualname}
                except (OSError,TypeError): pass
            del frame
            self.r.capture(owner['path']+'::'+op,op,'operation',args,out,
                explain(op=op.rstrip('_') if op=='add_' else op.replace('split_with_sizes','split')),
                op_source,parent_path=owner['path'],parents=parents,callsite=callsite)
        return out

class Recorder:
    def __init__(self, model, folder, meta, functional=True, budget_bytes=4*1024**3):
        self.model=model; self.folder=Path(folder); self.meta=meta; self.functional=functional
        self.folder.mkdir(parents=True,exist_ok=True)
        (self.folder/'tensors').mkdir(); (self.folder/'images').mkdir()
        self.events=[]; self.stack=[]; self.hooks=[]; self.producers={}; self.calls={}
        self.bytes=0; self.budget=budget_bytes; self.details={}; self.aliases={}; self.modules={}
        for path,m in model.named_modules(remove_duplicate=False):
            path=path or '$model'
            self.aliases.setdefault(id(m),[]).append(path); self.modules[id(m)]=m
        self.arch=[]
        self.source_roots=[Path(meta['source_root']).resolve()] if meta.get('source_root') else []
        for key,paths in self.aliases.items():
            m=self.modules[key]
            for path in paths:
                self.arch.append({'path':path,'type':type(m).__name__,
                    'params':sum(p.numel() for p in m.parameters(recurse=False)),
                    'total_params':sum(p.numel() for p in m.parameters()),
                    'from':getattr(m,'f',None),'explanation':self.module_explanation(m,path)})

    def module_explanation(self,module,path):
        result=explain(module)
        if self.meta['family']=='generic':
            if not type(module).__module__.startswith('torch.'):
                result={**result,'title':type(module).__name__,'detail':'用户自定义模块。请对照下方实际 forward、输入输出形状和张量来源理解；工作台不会仅凭类名推断语义目的。','formula':''}
            notes=self.meta.get('module_notes',{})
            note=notes.get(path,notes.get(type(module).__name__,{}))
            if isinstance(note,dict):result.update({k:str(v) for k,v in note.items() if k in {'title','detail','formula'}})
        return result

    def is_project_source(self,filename):
        try:
            p=Path(filename).resolve()
            return any(p.is_relative_to(root) for root in self.source_roots) or p.name=='adapters.py'
        except (OSError,ValueError):
            return False

    def parents(self, args):
        result=[]
        for _,t in tensors(args):
            prev=self.producers.get(id(t))
            if prev and prev[0]() is t and prev[1] not in result:
                result.append(prev[1])
        return result

    def resolve_path(self, module):
        paths=self.aliases[id(module)]
        if self.stack:
            prefix=self.stack[-1]['path']+'.'
            candidates=[p for p in paths if p.startswith(prefix) and '.' not in p[len(prefix):]]
            if candidates: return candidates[0]
        return paths[0]

    def enter(self,m,args,kwargs):
        path=self.resolve_path(m)
        src=source_of(type(m))
        self.stack.append({'path':path,'source':src,'type':type(m).__name__,
            'parents':self.parents((args,kwargs)),'input':shapes((args,kwargs))})

    def exit(self,m,args,kwargs,out):
        entry=self.stack.pop()
        self.capture(entry['path'],type(m).__name__,'module',args,out,self.module_explanation(m,entry['path']),entry['source'],
            parents=entry['parents'],input_shapes=entry['input'],
            parent_path=self.stack[-1]['path'] if self.stack else '')

    def capture(self,path,kind,category,args,out,explanation,source,parent_path='',parents=None,input_shapes=None,callsite=None):
        eid=len(self.events)
        self.calls[path]=self.calls.get(path,0)+1
        event={'id':eid,'path':path,'type':kind,'category':category,'parent_path':parent_path,
            'call':self.calls[path],'inputs':input_shapes if input_shapes is not None else shapes(args),
            'parents':parents or [],'outputs':[],'explanation':explanation,'source':source,
            'callsite':callsite or {}}
        # This code runs outside dispatch observation; snapshots never alter the input model.
        for i,(name,t) in enumerate(tensors(out)):
            if not t.numel(): continue
            arr=t.detach().cpu().numpy().copy()
            self.bytes+=arr.nbytes
            if self.bytes>self.budget:
                raise RuntimeError('本次张量超过 4 GiB 保存上限，已停止。请降低输入尺寸。已生成文件仍保留。')
            stem=f'{eid:04d}_{i:02d}'
            raw=f'tensors/{stem}.npy'; img=f'images/{stem}.png'; mosaic=f'images/{stem}_grid.png'
            np.save(self.folder/raw,arr,allow_pickle=False)
            grid=self.meta.get('grid')
            attention=('softmax' in kind.lower() or kind=='Softmax')
            layout='spatial' if arr.ndim==4 and not attention and self.meta['family'] in {'yolo','generic'} else 'matrix'
            if self.meta['family']=='dfine' and arr.ndim==4 and not attention:
                if path.startswith(('backbone.','encoder.')) and not path.startswith('encoder.encoder.'):
                    layout='spatial'
            if self.meta['family']=='transformer':
                if arr.ndim==4 and 'patch_embed' in path: layout='spatial'
                if arr.ndim==3 and grid and arr.shape[1]==grid[0]*grid[1]: layout='tokens'
            render_array(arr,self.folder/img,layout,grid)
            render_array(arr,self.folder/mosaic,layout,grid,'grid')
            finite=arr[np.isfinite(arr)]
            stats={'min':float(finite.min()),'max':float(finite.max()),'mean':float(finite.mean()),
                   'std':float(finite.std()),'zero_ratio':float(np.mean(arr==0))} if finite.size else {}
            event['outputs'].append({'name':name,'shape':list(arr.shape),'dtype':str(arr.dtype),
                'raw':raw,'image':img,'mosaic':mosaic,'bytes':arr.nbytes,'layout':layout,
                'planes':len(planes(arr,layout,grid)),'stats':stats,'nonfinite':int(arr.size-finite.size)})
            self.producers[id(t)]=(weakref.ref(t),eid)
        if event['outputs']:
            self.events.append(event)
            if len(self.events)%20==0:
                write_json(self.folder/'progress.json',{'status':'running','events':len(self.events),'bytes':self.bytes})

    def run(self,x):
        start=time.perf_counter()
        try:
            for m in self.modules.values():
                self.hooks.extend([m.register_forward_pre_hook(self.enter,with_kwargs=True),
                                   m.register_forward_hook(self.exit,with_kwargs=True)])
            with torch.no_grad(), (FunctionalRecorder(self) if self.functional else contextlib.nullcontext()):
                output=self.model(x)
                if self.meta['family']=='dfine':
                    self.postprocessed=self.model.postprocessor(output,
                        torch.tensor([[x.shape[-1],x.shape[-2]]],dtype=torch.int64))
        finally:
            for h in self.hooks: h.remove()
        meta={**self.meta,'parameters':sum(p.numel() for p in self.model.parameters()),
            'seconds_with_capture':round(time.perf_counter()-start,2),'bytes':self.bytes,
            'event_count':len(self.events),'torch':torch.__version__,
            'normalization':'每张可视化独立使用 1%–99% 分位拉伸；不可据颜色跨层比较绝对强度。原始 npy 无归一化、无精度转换。',
            'recording':'所有实际执行 nn.Module 的输出 + 选定 ATen add/cat/split/bmm/mm/softmax/sigmoid/topk/deform_conv2d/grid_sampler/SDPA，以及 DCNv2 的 offset/mask slice。不是所有 Python 行或底层算子。',
            'output_shape':shapes(output)}
        data={'meta':meta,'architecture':self.arch,'events':self.events}
        write_json(self.folder/'trace.json',data)
        # Source snapshots make the experiment readable even after the environment changes.
        sources={e['source']['file'] for e in self.events if e['source']['file']}
        source_manifest=[]; (self.folder/'sources').mkdir(exist_ok=True)
        for i,file in enumerate(sorted(sources)):
            p=Path(file)
            if p.is_file():
                b=p.read_bytes(); dest=f'sources/{i:02d}_{p.name}'; (self.folder/dest).write_bytes(b)
                source_manifest.append({'file':file,'snapshot':dest,'sha256':hashlib.sha256(b).hexdigest()})
        write_json(self.folder/'source_manifest.json',source_manifest)
        self.write_report(data)
        return data,output

    def write_report(self,data):
        lines=['# 模型拆解实验',f"\n模型：{data['meta']['name']}",
            f"\n权重：{data['meta']['weights']}",f"\n{data['meta']['recording']}",
            f"\n{data['meta']['normalization']}",
            '\n以下按执行完成顺序列出。分支网络不是一条顺序链，父模块输出与子模块输出会重复。\n']
        for e in self.events:
            lines += [f"\n## {e['id']:04d} · {e['path']} · {e['type']} · 调用 {e['call']}",
                e['explanation']['detail'],f"\n输入：`{e['inputs']}`",f"\n公式：`{e['explanation']['formula']}`",
                f"\n源码：{e['source']['file']}:{e['source']['line']} ({e['source']['method']})",
                '\n```python\n'+e['source']['code']+'\n```']
            for o in e['outputs']:
                lines += [f"\n{o['name']} · `{o['shape']}` · `{o['dtype']}` · [{o['raw']}]({o['raw']})",
                          f"\n![特征]({o['image']})"]
        (self.folder/'report.md').write_text('\n'.join(lines),encoding='utf-8')
