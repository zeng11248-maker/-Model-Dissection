"""Model loading/preprocessing is separate from the reusable recorder.

Local .pt files are executable pickle content: load your own trusted weights only.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
from profiles import (OFFICIAL,DEFAULT_WEIGHT,DCN_SOURCE,DCN_YAML,DCN_WEIGHT,
                      DFINE_ROOT,DFINE_SOURCE,DFINE_WEIGHT,is_dcn)
import numpy as np
import torch
from torch import nn
from PIL import Image, ImageOps

def select_yolo_source(choice,custom):
    source=DCN_SOURCE if is_dcn(choice,custom) else OFFICIAL
    existing=sys.modules.get('ultralytics')
    if existing is not None and not Path(existing.__file__).resolve().is_relative_to(source.resolve()):
        raise RuntimeError('检测到不同项目的 ultralytics 已被导入。请通过独立 worker 运行此模型。')
    sys.path.insert(0,str(source))
    return source

class TokenAttention(nn.Module):
    def __init__(self, dim=96, heads=4):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.softmax = nn.Softmax(dim=-1)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        attention = self.softmax((q @ k.transpose(-2, -1)) * (c // self.heads) ** -0.5)
        return self.proj((attention @ v).transpose(1, 2).reshape(b, n, c))

class TokenBlock(nn.Module):
    def __init__(self, dim=96):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attention = TokenAttention(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim*4), nn.GELU(), nn.Linear(dim*4, dim))

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        return x + self.mlp(self.norm2(x))

class TinyVisionTransformer(nn.Module):
    """Explicit attention teaching example; random weights, no semantic predictions."""
    def __init__(self, size=224):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, 96, 16, stride=16)
        self.position = nn.Parameter(torch.zeros(1, (size//16)**2, 96))
        self.blocks = nn.Sequential(TokenBlock(), TokenBlock())
        self.norm = nn.LayerNorm(96)

    def forward(self, x):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        x = x + self.position
        return self.norm(self.blocks(x))

USER_PREPROCESS=None
USER_OPTIONS={}

def load_model(choice, custom='', size=320):
    global USER_PREPROCESS, USER_OPTIONS
    if choice.startswith("imported-"):
        from model_import import load
        model,meta,USER_PREPROCESS=load(choice,size)
        USER_OPTIONS=meta.get("preprocess_options",{})
        return model,meta
    if choice=='dfine-s':
        return load_dfine(size)
    if choice == 'vit-demo':
        with torch.random.fork_rng():
            torch.manual_seed(26)
            model = TinyVisionTransformer(size)
        return model.eval(), {'name': 'Tiny ViT · 未训练教学模型', 'family': 'transformer',
            'weights': '随机初始化，固定 seed=26', 'grid': [size//16, size//16], 'classes': {}}
    source=select_yolo_source(choice,custom)
    from ultralytics import YOLO
    import ultralytics
    path = Path(custom) if choice == 'custom' else DCN_WEIGHT if choice=='dcn-trained' else DCN_YAML if choice=='dcn-yaml' else DEFAULT_WEIGHT
    if not path.is_file() or path.suffix.lower() not in {'.pt', '.yaml', '.yml'}:
        raise ValueError('模型路径不存在，或不是本地 .pt / .yaml 文件。')
    wrapper = YOLO(str(path))
    model = wrapper.model.cpu().float().eval()
    if is_dcn(choice,custom):
        if not any(type(m).__name__=='DCNv2Conv' for m in model.modules()):
            raise RuntimeError('期望 DCNv2 修改模型，但加载的结构未包含 DCNv2Conv。')
    if wrapper.task != 'detect':
        raise ValueError('当前 YOLO 适配器支持 detect；其它任务需扩展 adapters.py。')
    return model, {'name': ('YOLO26n_Backbone4_DCNv2 · CarDD' if is_dcn(choice,custom) else path.stem), 'family': 'yolo', 'weights': str(path.resolve()),
        'adapter':choice,'source_profile':'修改版 DCNv2 源码' if is_dcn(choice,custom) else '官方源码',
        'config_path':str(DCN_YAML) if is_dcn(choice,custom) else str(path) if path.suffix!='.pt' else '',
        'ultralytics': ultralytics.__version__, 'source_root': str(Path(ultralytics.__file__).parent),
        'classes': wrapper.names, 'grid': None, 'task': wrapper.task,
        'yaml': getattr(model, 'yaml', {}), 'end2end': bool(getattr(model.model[-1], 'end2end', False)),
        'reg_max': getattr(model.model[-1], 'reg_max', None), 'trained': path.suffix.lower()=='.pt'}

def load_dfine(size):
    sys.path.insert(0,str(DFINE_SOURCE))
    from src.core import YAMLConfig
    config=YAMLConfig(str(DFINE_ROOT/'cardd.yml'))
    model=config.model.cpu().float().eval()
    state=torch.load(DFINE_WEIGHT,map_location='cpu',weights_only=False)
    # The packaged best.pth contains model; support an EMA checkpoint explicitly too.
    key='ema.module' if 'ema' in state and 'module' in state['ema'] else 'model'
    weights=state['ema']['module'] if key=='ema.module' else state['model']
    model.load_state_dict(weights,strict=True)
    # Load native 640 caches strictly before enabling dynamic positional/anchor generation.
    # No learned parameters are discarded or resized for smaller inspection inputs.
    model.encoder.eval_spatial_size=None
    model.decoder.eval_spatial_size=None
    # Inspect the project's own postprocessor as a separately named callable module.
    # DFINE.forward remains unchanged; Recorder invokes this after raw predictions.
    model.add_module('postprocessor',config.postprocessor.cpu().eval())
    return model,{'name':'D-FINE-S · CarDD','family':'dfine','adapter':'dfine-s',
        'source_profile':'D-FINE-S 本地项目源码','source_root':str(DFINE_SOURCE),
        'weights':str(DFINE_WEIGHT),'checkpoint_key':key,'trained':True,
        'config_path':str(DFINE_ROOT/'cardd.yml'),'yaml':config.yaml_cfg,
        'grid':None,'task':'detect','eval_spatial_size':None,'native_input_size':640,
        'runtime_note':'严格加载完整 640 检查点后，使用源码动态位置编码与 anchors 支持当前尺寸；未调用 deploy 或融合。',
        'classes':dict(enumerate(['dent','scratch','crack','glass shatter','lamp broken','tire flat']))}

def preprocess_for(choice,image,size):
    if choice.startswith('imported-'):
        original=ImageOps.exif_transpose(image).convert('RGB')
        if USER_PREPROCESS:
            value=USER_PREPROCESS(original,size)
            extra=value if isinstance(value,dict) else {}
            x=extra.get('tensor') if extra else value
            if not isinstance(x,torch.Tensor):raise ValueError('自定义 preprocess 需要返回 torch.Tensor 或含 tensor 的字典')
            if x.ndim==3:x=x.unsqueeze(0)
            if x.ndim!=4 or x.shape[0]!=1:raise ValueError('当前图像适配输入需要 [1,C,H,W]；其他输入请用 nn.Module 包装为图像入口')
            return x.cpu().float(),original,extra.get('image',original.resize((size,size))),{'method':'用户自定义 preprocess；预览不保证等于标准化后的数值输入。',**extra.get('metadata',{})}
        if USER_OPTIONS.get('resize','letterbox')=='stretch':
            display=original.resize((size,size),Image.Resampling.BILINEAR)
            x=torch.from_numpy(np.array(display,dtype=np.float32).transpose(2,0,1)[None].copy())/255
            info={'method':'RGB → 双线性直接缩放 → BCHW /255 → 配置的 mean/std'}
        else:
            x,_,display,info=preprocess(original,size)
            info['method']+=' → 配置的 mean/std'
        mean=torch.tensor(USER_OPTIONS.get('mean',[0,0,0])).reshape(1,3,1,1)
        std=torch.tensor(USER_OPTIONS.get('std',[1,1,1])).reshape(1,3,1,1)
        return (x-mean)/std,original,display,info
    if choice!='dfine-s':
        return preprocess(image,size)
    from torchvision.transforms import Compose,Resize,ToTensor
    original=ImageOps.exif_transpose(image).convert('RGB')
    pipeline=Compose([Resize((size,size)),ToTensor()])
    x=pipeline(original).unsqueeze(0)
    display=Resize((size,size))(original)
    return x,original,display,{'original_size':list(original.size),'resized_size':[size,size],
        'pad':[0,0],'scale_xy':[size/original.width,size/original.height],
        'method':'D-FINE 项目 predict.py：EXIF → RGB → torchvision Resize((H,W)) → ToTensor /255；直接缩放，无 YOLO 补边。'}

def preprocess(image, size):
    image = ImageOps.exif_transpose(image).convert('RGB')
    w, h = image.size
    scale = min(size / w, size / h)
    rw, rh = round(w*scale), round(h*scale)
    left, top = round((size-rw)/2-0.1), round((size-rh)/2-0.1)
    resized = image.resize((rw, rh), Image.Resampling.BILINEAR)
    padded = Image.new('RGB', (size, size), (114, 114, 114))
    padded.paste(resized, (left, top))
    array = np.array(padded, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
    return torch.from_numpy(array.copy()), image, padded, {'original_size': [w,h],
        'resized_size': [rw,rh], 'pad': [left,top], 'scale': scale,
        'method': 'EXIF → RGB → 等比双线性缩放 → 114 padding → BCHW → float32 / 255（本工作台实现）'}
