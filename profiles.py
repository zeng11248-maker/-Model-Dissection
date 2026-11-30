"""Portable model locations; all defaults stay inside this distribution."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
DCN_PROJECT=ROOT/'vendor/yolo_dcn'
DCN_SOURCE=DCN_PROJECT
DCN_YAML=ROOT/'assets/configs/dcn.yaml'
DCN_WEIGHT=ROOT/'assets/weights/dcn-best.pt'
DFINE_ROOT=ROOT/'vendor/dfine'
DFINE_SOURCE=DFINE_ROOT
DFINE_WEIGHT=ROOT/'assets/weights/dfine-best.pth'
DFINE_PYTHON=Path(sys.executable)
OFFICIAL=ROOT/'vendor/yolo_official'
DEFAULT_WEIGHT=ROOT/'assets/weights/yolo26n.pt'
def is_dcn(choice,custom=''):
    return choice in {'dcn-trained','dcn-yaml'} or (choice=='custom' and bool(custom) and (Path(custom).resolve().is_relative_to(DCN_PROJECT) or Path(custom).resolve()==DCN_YAML))
def models():
    from model_import import catalog
    return catalog()+[
        {'id':'dcn-trained','name':'YOLO26n Backbone4 DCNv2 · 示例权重','available':DCN_WEIGHT.is_file(),'source':str(DCN_SOURCE),'config':str(DCN_YAML)},
        {'id':'dfine-s','name':'D-FINE-S · 示例权重','available':DFINE_WEIGHT.is_file(),'source':str(DFINE_SOURCE),'config':str(DFINE_ROOT/'cardd.yml')},
        {'id':'dcn-yaml','name':'YOLO26n Backbone4 DCNv2 · 未训练架构','available':DCN_YAML.is_file(),'source':str(DCN_SOURCE),'config':str(DCN_YAML)},
        {'id':'yolo26n','name':'YOLO26n · 官方示例权重','available':DEFAULT_WEIGHT.is_file(),'source':str(OFFICIAL)},
        {'id':'custom','name':'本地 Ultralytics 权重 / YAML','available':True},
        {'id':'vit-demo','name':'Tiny ViT · 未训练教学示例','available':True}]
