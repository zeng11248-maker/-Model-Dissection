"""One startup path for portable packages and source checkouts."""
import argparse,json,os,socket,subprocess,sys,time,urllib.request,webbrowser
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def probe(port):
    try:
        client=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with client.open(f'http://127.0.0.1:{port}/api/config',timeout=1) as response:data=json.load(response)
        return Path(data.get('runs_dir','')).resolve()==ROOT/'runs'
    except (OSError,ValueError):return False
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=8766);parser.add_argument('--no-browser',action='store_true');parser.add_argument('--stop',action='store_true');args=parser.parse_args()
    (ROOT/'cache').mkdir(exist_ok=True)
    record=ROOT/'cache/service.json'
    if args.stop:
        if record.exists():
            data=json.loads(record.read_text(encoding='utf-8'))
            if probe(data['port']):
                client=urllib.request.build_opener(urllib.request.ProxyHandler({}))
                request=urllib.request.Request(f"http://127.0.0.1:{data['port']}/api/shutdown",data=b'{}',headers={'Content-Type':'application/json','Origin':f"http://127.0.0.1:{data['port']}"})
                client.open(request,timeout=5).close()
                print('服务已停止；实验文件已保留。')
        return
    if record.exists():
        try:
            old=json.loads(record.read_text(encoding='utf-8'))
            if probe(old['port']):
                if not args.no_browser:webbrowser.open(f"http://127.0.0.1:{old['port']}")
                return
        except (OSError,ValueError,KeyError):pass
    python=ROOT/'runtime/python.exe'
    if not python.is_file():python=Path(sys.executable)
    port=args.port
    for port in range(args.port,args.port+30):
        if probe(port):break
        with socket.socket() as sock:
            try:sock.bind(('127.0.0.1',port));break
            except OSError:continue
    else:raise RuntimeError('没有可用的本机端口。')
    if not probe(port):
        env=os.environ.copy();env.pop('PYTHONPATH',None);env.pop('PYTHONHOME',None)
        env.update(PYTHONUTF8='1',PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',YOLO_AUTOINSTALL='false')
        with (ROOT/'cache/service.log').open('ab') as log:
            child=subprocess.Popen([str(python),'-B','-s','-u',str(ROOT/'server.py'),'--port',str(port)],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        record.write_text(json.dumps({'pid':child.pid,'port':port}),encoding='utf-8')
        deadline=time.monotonic()+90
        while not probe(port):
            if child.poll() is not None:raise RuntimeError('启动失败，详情见 cache/service.log；源码版请先安装依赖。')
            if time.monotonic()>deadline:raise RuntimeError('启动超时，详情见 cache/service.log。')
            time.sleep(.3)
    print(f'工作台已就绪：http://127.0.0.1:{port}',flush=True)
    if not args.no_browser:webbrowser.open(f'http://127.0.0.1:{port}')
if __name__=='__main__':
    try:main()
    except Exception as exc:
        print(str(exc),file=sys.stderr)
        if os.name=='nt':
            import ctypes
            ctypes.windll.user32.MessageBoxW(None,str(exc),'模型拆解工作台',0x10)
        raise SystemExit(1)
