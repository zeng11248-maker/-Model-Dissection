"""Minimal image-model import example. Random initialization, not a detector."""
import torch
from torch import nn
class MyVisionModel(nn.Module):
    def __init__(self,channels=16):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv2d(3,channels,3,padding=1),nn.BatchNorm2d(channels),nn.SiLU())
        self.block=nn.Sequential(nn.Conv2d(channels,channels,3,padding=1),nn.ReLU())
        self.pool=nn.AdaptiveAvgPool2d(1)
        self.head=nn.Linear(channels,5)
    def forward(self,x):
        x=self.stem(x)
        x=x+self.block(x)
        return {'features':x,'logits':self.head(self.pool(x).flatten(1))}
def build_model(channels=16,weights_path=None):
    with torch.random.fork_rng():
        torch.manual_seed(123)
        model=MyVisionModel(channels)
    if weights_path:
        model.load_state_dict(torch.load(weights_path,map_location='cpu',weights_only=False),strict=True)
    return model
