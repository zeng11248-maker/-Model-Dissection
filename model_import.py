"""A local source registry, independent of any specific detection framework."""
import ast
import os
import importlib
import importlib.util
import json
import shutil
import uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parent
LIBRARY=ROOT/'models/imported'
SKIP={'.git','.venv','venv','environment','runtime','node_modules','__pycache__','runs','cache','dataset','datasets','.idea'}
SUFFIXES={'.py','.yaml','.yml','.json','.txt','.toml','.cfg','.ini','.md','.csv','.vocab','.model','.merges','.names','.xml'}
def project_files(root):
    for base,dirs,files in os.walk(root,followlinks=False):
        dirs[:]=[d for d in dirs if d not in SKIP and not (Path(base)/d).is_symlink()]
        for name in files:
            p=Path(base)/name
            if not p.is_symlink():yield p

def read_manifest(key):
    if not key.startswith('imported-') or any(c not in '0123456789abcdef' for c in key[9:]) or len(key)!=21:
        raise ValueError('无效的模型编号')
    folder=LIBRARY/key
    return folder,json.loads((folder/'model.json').read_text(encoding='utf-8'))
def catalog():
    result=[]
    if not LIBRARY.is_dir():return result
    for path in sorted(LIBRARY.glob('imported-*/model.json')):
        try:
            m=json.loads(path.read_text(encoding='utf-8'))
            result.append({'id':path.parent.name,'name':m['name'],'available':True,'source':str(path.parent/'source'),'imported':True})
        except (OSError,ValueError,KeyError):pass
    return result
def scan_source(path):
    root=Path(path).expanduser().resolve()
    if not root.is_dir():raise ValueError('源码目录不存在')
    candidates=[]
    for p in project_files(root):
        if p.suffix!='.py':continue
        if any(v in SKIP for v in p.relative_to(root).parts):continue
        if len(candidates)>=100:break
        try:
            tree=ast.parse(p.read_text(encoding='utf-8-sig'))
            for node in tree.body:
                if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and not node.name.startswith('_'):
                    candidates.append({'entry':p.relative_to(root).as_posix()+':'+node.name,'kind':'class' if isinstance(node,ast.ClassDef) else 'function'})
        except (OSError,UnicodeError,SyntaxError):continue
    return {'root':str(root),'entries':candidates[:100]}
def register(body):
    if body.get('trusted') is not True:raise ValueError('请确认源码与权重来自你信任的项目。')
    root=Path(body['source']).expanduser().resolve()
    if not root.is_dir() or root==root.parent or ROOT.is_relative_to(root) or LIBRARY.is_relative_to(root):raise ValueError('请选择具体模型项目目录，不能选择磁盘根目录或工作台上级目录。')
    entry=body.get('entry','').strip()
    if body.get('loader')=='ultralytics' and ':' not in entry:entry+=':YOLO'
    if ':' not in entry:raise ValueError('入口格式为 model.py:build_model 或 package.module:Model')
    location,name=entry.rsplit(':',1)
    if not name.isidentifier():raise ValueError('构建函数或类名无效')
    if location.endswith('.py'):
        file=(root/location).resolve()
        if not file.is_relative_to(root) or not file.is_file():raise ValueError('入口文件必须位于源码目录内')
    elif body.get('loader')=='ultralytics' and location.endswith(('.yaml','.yml')):
        if not (root/location).resolve().is_relative_to(root) or not (root/location).is_file():raise ValueError('YAML 不存在')
    elif not all(p.isidentifier() for p in location.split('.')):raise ValueError('模块名格式无效')
    if body.get('loader')=='factory':body['factory_handles_weights']=True
    kwargs=body.get('kwargs',{})
    if not isinstance(kwargs,dict):raise ValueError('构建参数必须是 JSON 对象')
    preprocess=body.get('preprocess',{})
    if preprocess.get('resize','letterbox') not in {'letterbox','stretch'}:raise ValueError('缩放方式无效')
    for field,default in [('mean',[0,0,0]),('std',[1,1,1])]:
        values=preprocess.get(field,default)
        if not isinstance(values,list) or len(values)!=3 or not all(isinstance(v,(int,float)) for v in values):raise ValueError(field+' 需为 3 个数值')
        if field=='std' and any(v<=0 for v in values):raise ValueError('std 必须大于零')
    key='imported-'+uuid.uuid4().hex[:12];dest=LIBRARY/key
    source=dest/'source';source.mkdir(parents=True)
    count=0;total=0
    try:
        for p in project_files(root):
            rel=p.relative_to(root)
            if any(v in SKIP for v in rel.parts) or not p.is_file() or p.is_symlink():continue
            if p.suffix.lower() not in SUFFIXES and p.name not in {'LICENSE','NOTICE','COPYING'}:continue
            total+=p.stat().st_size;count+=1
            if total>300*1024**2 or count>20000:raise ValueError('源码超过 300 MiB 或 20000 文件，请选择精简的源码目录。')
            target=source/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
        weight=body.get('weights','').strip();saved_weight=''
        if weight:
            original=Path(weight).expanduser().resolve()
            if not original.is_file() or original.suffix.lower() not in {'.pt','.pth','.bin','.safetensors'}:raise ValueError('权重文件不存在或类型不支持')
            saved_weight='weights'+original.suffix.lower();shutil.copy2(original,dest/saved_weight)
        manifest={'name':str(body.get('name') or root.name)[:120],'entry':entry,'kwargs':kwargs,
            'weights':saved_weight,'checkpoint_key':body.get('checkpoint_key',''),
            'loader':body.get('loader','state_dict'),'preprocess':preprocess,
            'python':body.get('python','').strip(),'files':count,'source_bytes':total,
            'factory_handles_weights':bool(body.get('factory_handles_weights',False))}
        if manifest['loader'] not in {'state_dict','ultralytics','factory'}:raise ValueError('加载类型无效')
        (dest/'model.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
        return {'id':key,'name':manifest['name'],'files':count}
    except Exception:
        # Leave a recoverable failed import for diagnostics; no destructive deletion.
        (dest/'IMPORT_FAILED.txt').write_text('Import failed; this folder can be inspected or removed manually.',encoding='utf-8')
        raise
def runtime_for(key):
    import sys
    if not key.startswith('imported-'):return sys.executable
    _,m=read_manifest(key)
    python=m.get('python') or sys.executable
    if not Path(python).is_file():raise ValueError('所选 Python 解释器不存在')
    return python
def load(key,size):
    import sys,torch
    folder,m=read_manifest(key);source=folder/'source';sys.path.insert(0,str(source))
    weight=folder/m['weights'] if m['weights'] else None
    if m['loader']=='ultralytics':
        from ultralytics import YOLO
        model=YOLO(str(weight) if weight else str(source/m['entry'].split(':')[0])).model
        callback=None
    else:
        location,name=m['entry'].rsplit(':',1)
        if location.endswith('.py'):
            file=(source/location).resolve()
            spec=importlib.util.spec_from_file_location('workbench_user_model',file)
            module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
        else:module=importlib.import_module(location)
        kwargs=dict(m['kwargs'])
        if m['factory_handles_weights']:kwargs['weights_path']=str(weight) if weight else None
        built=getattr(module,name)(**kwargs)
        callback=built.get('preprocess') if isinstance(built,dict) else None
        extra=built.get('metadata',{}) if isinstance(built,dict) else {}
        model=built['model'] if isinstance(built,dict) else built
        if not isinstance(model,torch.nn.Module):raise ValueError('构建入口应返回 nn.Module，或含 model 的字典。')
        if weight and not m['factory_handles_weights']:
            if weight.suffix=='.safetensors':
                from safetensors.torch import load_file
                state=load_file(str(weight))
            else:state=torch.load(weight,map_location='cpu',weights_only=False)
            for part in str(m['checkpoint_key']).split('.'):
                if part:state=state[part]
            model.load_state_dict(state,strict=True)
    model=model.cpu().float().eval()
    metadata={'name':m['name'],'family':'generic','adapter':key,'source_profile':'用户导入源码',
        'source_root':str(source),'weights':str(weight) if weight else '用户构建；无工作台加载权重',
        'trained':True if weight else None,'grid':None,'classes':{},'preprocess_options':m['preprocess'],
        'config_path':str(folder/'model.json'),'import_manifest':m,
        'explanation_note':'自定义模块自动提供源码与张量事实；未知模块不自动推断语义目的。'}
    if m['loader']!='ultralytics':metadata.update({k:v for k,v in extra.items() if k in {'grid','classes','note','trained'}})
    note_file=source/'model_notes.json'
    if note_file.is_file():metadata['module_notes']=json.loads(note_file.read_text(encoding='utf-8'))
    return model,metadata,callback
