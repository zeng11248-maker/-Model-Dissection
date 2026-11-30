"""Loopback-only model dissection desktop, standard-library HTTP server."""
import argparse
import base64
import datetime
import hashlib
import io
import json
import os
import sys
import subprocess
import threading
import traceback
import uuid
import webbrowser
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs, unquote

ROOT=Path(__file__).resolve().parent
for key,sub in [('YOLO_CONFIG_DIR','ultralytics'),('MPLCONFIGDIR','matplotlib')]:
    os.environ[key]=str(ROOT/'cache'/sub)
os.environ['YOLO_AUTOINSTALL']='false'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import numpy as np
import torch
from PIL import Image,ImageDraw
from adapters import load_model,preprocess_for,DEFAULT_WEIGHT
from profiles import models,DFINE_PYTHON
from recorder import Recorder,write_json,render_array

RUNS=ROOT/'runs'; RUNS.mkdir(exist_ok=True)
STATE={}; LOCK=threading.Lock(); BUSY=threading.Lock()
torch.set_num_threads(4)

def run_job(run_id,body):
    folder=RUNS/run_id
    try:
        folder.mkdir(exist_ok=True)
        request=folder/'request.json'
        write_json(request,body)
        from model_import import runtime_for
        python=runtime_for(body.get('model',''))
        env=os.environ.copy()
        env.update(PYTHONUTF8='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1')
        env.pop('PYTHONPATH',None); env.pop('PYTHONHOME',None)
        with (folder/'worker.log').open('wb') as log:
            result=subprocess.run([python,'-B','-u',str(ROOT/'worker.py'),str(request)],cwd=ROOT,
                env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if (folder/'error.json').is_file():
            state=json.loads((folder/'error.json').read_text(encoding='utf-8'))
        elif result.returncode:
            raise RuntimeError(f'模型进程退出（{result.returncode}），详情见实验 worker.log。')
        else:
            state={'status':'complete','id':run_id,**json.loads((folder/'progress.json').read_text(encoding='utf-8'))}
    except Exception as exc:
        state={'status':'error','id':run_id,'error':str(exc)}
        folder.mkdir(exist_ok=True);write_json(folder/'error.json',state)
    finally:
        BUSY.release()
        with LOCK: STATE[run_id]=state

def run_experiment(run_id,body):
    folder=RUNS/run_id
    try:
        size=int(body.get('size',320))
        if size not in (224,320,640): raise ValueError('输入尺寸只能是 224 / 320 / 640。')
        binary=base64.b64decode(body['image'].split(',')[-1],validate=True)
        if len(binary)>20*1024**2: raise ValueError('图片超过 20 MiB。')
        image=Image.open(io.BytesIO(binary))
        if image.width*image.height>40_000_000: raise ValueError('图片超过 4000 万像素，请先缩小。')
        choice=body.get('model','dcn-trained')
        model,meta=load_model(choice,body.get('custom',''),size)
        x,original,padded,prep=preprocess_for(choice,image,size)
        folder.mkdir(exist_ok=True)
        (folder/'upload.bin').write_bytes(binary)
        original.save(folder/'original.png'); padded.save(folder/'input.png')
        np.save(folder/'input.npy',x.numpy(),allow_pickle=False)
        meta.update({'run_id':run_id,'created':datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
            'filename':str(body.get('filename','image'))[:240],'preprocessing':prep,'input_size':size,
            'original':'original.png','input':'input.png','input_sha256':hashlib.sha256(binary).hexdigest(),
            'note':str(body.get('note',''))[:2000],'device':'cpu','mode':'eval / no_grad / 未融合 BN'})
        meta['python']=sys.executable
        if meta.get('config_path') and Path(meta['config_path']).is_file():
            config_bytes=Path(meta['config_path']).read_bytes()
            (folder/'model_config.yaml').write_bytes(config_bytes)
            meta['config_sha256']=hashlib.sha256(config_bytes).hexdigest()
        weight=Path(meta['weights'])
        if weight.is_file():
            meta['weights_sha256']=hashlib.sha256(weight.read_bytes()).hexdigest()
        recorder=Recorder(model,folder,meta,bool(body.get('functional',True)))
        data,output=recorder.run(x)
        if meta['family'] in {'yolo','dfine'}:
            result=output[0] if isinstance(output,tuple) else output
            boxes=[]; canvas=padded.copy(); draw=ImageDraw.Draw(canvas)
            if meta['family']=='dfine':
                post=recorder.postprocessed[0]
                rows=torch.cat([post['boxes'],post['scores'][:,None],post['labels'][:,None]],-1).numpy()
            else:
                rows=result[0].detach().numpy() if meta.get('end2end') and result.ndim==3 and result.shape[-1]==6 else None
            if rows is not None:
                for row in rows:
                    x1,y1,x2,y2,score,cls=map(float,row)
                    if score<0.25: continue
                    label=str(meta['classes'].get(int(cls),int(cls)))
                    coords=[max(0,min(size,v)) for v in (x1,y1,x2,y2)]
                    if coords[2]<coords[0] or coords[3]<coords[1]: continue
                    draw.rectangle(coords,outline='#64ffb7',width=2)
                    draw.text((coords[0],coords[1]),f'{label} {score:.2f}',fill='#64ffb7')
                    boxes.append({'xyxy_input':coords,'score':score,'class':int(cls),'label':label})
                canvas.save(folder/'detections.png')
            write_json(folder/'detections.json',{'threshold':0.25,'boxes':boxes,
                'note':'检测框在当前模型输入坐标系；YOLO 使用端到端输出，D-FINE 使用 focal 类别 sigmoid + top-300 + cxcywh 解码。'})
        write_json(folder/'progress.json',{'status':'complete','events':len(data['events']),'bytes':data['meta']['bytes']})
        with LOCK: STATE[run_id]={'status':'complete','id':run_id,'events':len(data['events'])}
    except Exception as exc:
        error={'status':'error','id':run_id,'error':str(exc)}
        folder.mkdir(exist_ok=True)
        write_json(folder/'error.json',error)
        (folder/'error.log').write_text(traceback.format_exc(),encoding='utf-8')
        with LOCK: STATE[run_id]=error
        print(traceback.format_exc(),flush=True)
        raise

class Handler(BaseHTTPRequestHandler):
    def log_message(self,fmt,*args):
        if '/api/status' not in args[0]: super().log_message(fmt,*args)

    def headers_common(self):
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Security-Policy',"default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'")

    def json(self,value,status=200):
        binary=json.dumps(value,ensure_ascii=False,default=str).encode('utf-8')
        self.send_response(status); self.headers_common(); self.send_header('Content-Type','application/json; charset=utf-8')
        self.send_header('Content-Length',str(len(binary))); self.end_headers(); self.wfile.write(binary)

    def allowed(self):
        host=self.headers.get('Host','')
        if host not in {f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}'}: return False
        origin=self.headers.get('Origin')
        return origin is None or origin in {'http://'+host}

    def file(self,path,download=False):
        import mimetypes
        if not path.is_file(): return self.json({'error':'文件不存在'},404)
        self.send_response(200); self.headers_common()
        self.send_header('Content-Type',mimetypes.guess_type(path.name)[0] or 'application/octet-stream')
        self.send_header('Content-Length',str(path.stat().st_size))
        if download: self.send_header('Content-Disposition',f'attachment; filename="{path.name}"')
        self.end_headers()
        with path.open('rb') as f:
            while block:=f.read(1024*1024): self.wfile.write(block)

    def do_GET(self):
        if not self.allowed(): return self.json({'error':'仅允许本机访问'},403)
        url=urlparse(self.path); path=unquote(url.path); query=parse_qs(url.query)
        try:
            if path=='/api/config':
                return self.json({'models':models(),'version':3,
                    'runs_dir':str(RUNS),'source':'用户源码导入 + 独立模型适配器','default_weight':str(DEFAULT_WEIGHT)})
            if path=='/api/history':
                result=[]
                for p in sorted(RUNS.iterdir(),reverse=True):
                    trace=p/'trace.json'
                    progress=p/'progress.json'
                    if trace.exists() and progress.is_file():
                        try:
                            if json.loads(progress.read_text(encoding='utf-8')).get('status')!='complete': continue
                            m=json.loads(trace.read_text(encoding='utf-8'))['meta']
                            result.append({k:m.get(k) for k in ('run_id','created','name','filename','event_count','bytes','note')})
                        except (OSError,ValueError): pass
                return self.json(result)
            if path.startswith('/api/status/'):
                rid=path.rsplit('/',1)[-1]
                with LOCK: state=STATE.get(rid,{'status':'unknown'})
                progress=RUNS/rid/'progress.json'
                if state['status']=='running' and progress.is_file():
                    try:
                        detail=json.loads(progress.read_text(encoding='utf-8'))
                        detail.pop('status',None)
                        state={**state,**detail}
                    except ValueError: pass
                return self.json(state)
            if path.startswith('/api/channel/'):
                rid=path.rsplit('/',1)[-1]; folder=(RUNS/rid).resolve()
                if not folder.is_relative_to(RUNS.resolve()): raise ValueError('无效实验')
                data=json.loads((folder/'trace.json').read_text(encoding='utf-8'))
                event=data['events'][int(query.get('event',[0])[0])]
                out=event['outputs'][int(query.get('output',[0])[0])]
                channel=int(query.get('channel',[0])[0])
                if not 0<=channel<out['planes']: raise ValueError('通道超出范围')
                array=np.load(folder/out['raw'],mmap_mode='r',allow_pickle=False)
                cache=folder/f'images/channel_{event["id"]}_{event["outputs"].index(out)}_{channel}.png'
                if not cache.exists(): render_array(array,cache,out['layout'],data['meta'].get('grid'),'channel',channel)
                return self.file(cache)
            if path.startswith('/api/export/'):
                rid=path.rsplit('/',1)[-1]; folder=(RUNS/rid).resolve()
                if folder.parent!=RUNS.resolve() or not (folder/'trace.json').is_file(): raise ValueError('实验尚未完成')
                archive=RUNS/(rid+'.zip')
                latest=max(f.stat().st_mtime for f in folder.rglob('*') if f.is_file())
                if not archive.exists() or archive.stat().st_mtime<latest:
                    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
                        for f in folder.rglob('*'):
                            if f.is_file(): z.write(f,str(f.relative_to(folder)))
                return self.file(archive,True)
            if path.startswith('/runs/'):
                target=(ROOT/path.lstrip('/')).resolve()
                if not target.is_relative_to(RUNS.resolve()): raise ValueError('无效路径')
                return self.file(target,'download' in query)
            static=(ROOT/'static'/('index.html' if path=='/' else path.lstrip('/'))).resolve()
            if not static.is_relative_to((ROOT/'static').resolve()): raise ValueError('无效路径')
            return self.file(static)
        except (ValueError,KeyError,IndexError,OSError) as exc:
            return self.json({'error':str(exc)},400)

    def do_POST(self):
        if not self.allowed(): return self.json({'error':'仅允许同源本机操作'},403)
        if self.path=='/api/shutdown':
            if BUSY.locked():return self.json({'error':'实验正在运行，请等待完成后停止。'},409)
            self.json({'status':'stopping'})
            threading.Thread(target=self.server.shutdown,daemon=True).start()
            return
        if self.path in {'/api/import-model','/api/scan-source','/api/pick-path'}:
            try:
                length=int(self.headers.get('Content-Length','0'))
                if not 0<length<1024**2:return self.json({'error':'导入配置过大'},413)
                body=json.loads(self.rfile.read(length))
                from model_import import register,scan_source
                if self.path=='/api/import-model':return self.json(register(body),201)
                if self.path=='/api/scan-source':return self.json(scan_source(body['source']))
                import tkinter as tk
                from tkinter import filedialog
                root=tk.Tk();root.withdraw();root.attributes('-topmost',True)
                try:
                    chosen=filedialog.askdirectory(parent=root,title='选择模型源码目录') if body.get('kind')=='directory' else filedialog.askopenfilename(parent=root,title='选择本地文件')
                finally:root.destroy()
                return self.json({'path':chosen})
            except Exception as exc:return self.json({'error':str(exc)},400)
        if self.path!='/api/run': return self.json({'error':'接口不存在'},404)
        try:
            length=int(self.headers.get('Content-Length','0'))
            if not 0<length<29*1024**2: return self.json({'error':'图片请求过大，限制 20 MiB 图片'},413)
            body=json.loads(self.rfile.read(length))
            if not body.get('image'): return self.json({'error':'请先上传图片'},400)
            if not BUSY.acquire(blocking=False): return self.json({'error':'已有实验运行中，请等待完成'},409)
            rid=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6]
            with LOCK: STATE[rid]={'status':'running','id':rid,'events':0}
            threading.Thread(target=run_job,args=(rid,body),daemon=True).start()
            self.json({'id':rid,'status':'running'},202)
        except (ValueError,KeyError) as exc:
            self.json({'error':str(exc)},400)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--port',type=int,default=8766); parser.add_argument('--open',action='store_true')
    args=parser.parse_args(); server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    print(f'Model Workbench: http://127.0.0.1:{args.port}',flush=True)
    print(f'Experiments: {RUNS}',flush=True)
    if args.open: webbrowser.open(f'http://127.0.0.1:{args.port}')
    try: server.serve_forever()
    except KeyboardInterrupt: server.server_close()
