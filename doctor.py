"""A read-only environment report and a real CPU DCNv2 smoke test."""
import importlib,importlib.metadata as md,json,platform,sys
from pathlib import Path
def main():
    report={'python':sys.version,'executable':sys.executable,'platform':platform.platform(),'checks':{}}
    for name in ['torch','torchvision','numpy','PIL','yaml','tensorboard','transformers','safetensors']:
        try:
            m=importlib.import_module(name);report['checks'][name]={'ok':True,'file':str(getattr(m,'__file__','')),'version':str(getattr(m,'__version__',''))}
        except Exception as exc:report['checks'][name]={'ok':False,'error':str(exc)}
    try:
        import torch
        from torchvision.ops import deform_conv2d
        x=torch.ones(1,1,5,5);offset=torch.zeros(1,18,5,5);weight=torch.ones(1,1,3,3);mask=torch.ones(1,9,5,5)
        value=deform_conv2d(x,offset,weight,padding=(1,1),mask=mask)
        assert value[0,0,2,2].item()==9
        report['checks']['cpu_deform_conv2d']={'ok':True}
    except Exception as exc:report['checks']['cpu_deform_conv2d']={'ok':False,'error':str(exc)}
    report['passed']=all(x['ok'] for x in report['checks'].values())
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return 0 if report['passed'] else 1
if __name__=='__main__':raise SystemExit(main())
