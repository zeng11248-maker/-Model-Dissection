# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
"""Modulated deformable 3x3 convolution for the isolated YOLO26n backbone index-4 experiment.

Uses torchvision's official CUDA operator. Offsets start at zero and modulation
masks at sigmoid(0)=0.5, as in the standard modulated DCN initialization.
Conv/BN state-dict names match the regular Ultralytics Conv for weight transfer.
"""
from copy import deepcopy

import torch
from torch import nn
from torchvision.ops import DeformConv2d, deform_conv2d

from .block import C3k2
from .conv import Conv


class DCNv2Conv(nn.Module):
    """Modulated DCNv2 + BatchNorm + the original activation (one offset group)."""

    skip_thop_profile = True

    def __init__(self, original: Conv):
        super().__init__()
        c = original.conv
        if c.kernel_size != (3, 3) or c.padding_mode != 'zeros':
            raise ValueError('DCNv2Conv only replaces zero-padded 3x3 Conv modules')
        self.conv = DeformConv2d(c.in_channels, c.out_channels, c.kernel_size,
                                c.stride, c.padding, c.dilation, c.groups,
                                bias=c.bias is not None)
        self.conv.load_state_dict(c.state_dict())
        self.offset_mask = nn.Conv2d(c.in_channels, 27, c.kernel_size,
                                     c.stride, c.padding, dilation=c.dilation, bias=True)
        nn.init.zeros_(self.offset_mask.weight)
        nn.init.zeros_(self.offset_mask.bias)
        self.bn = deepcopy(original.bn)
        self.act = deepcopy(original.act)

    def forward(self, x):
        # Channels 0:18 are interleaved (dy, dx) offsets; 18:27 are mask logits.
        offset_mask = self.offset_mask(x)
        offset = offset_mask[:, :18].contiguous()
        mask = offset_mask[:, 18:].sigmoid().contiguous()
        # Keep sampling/accumulation in FP32 even with AMP or half checkpoints.
        # Casts retain gradients; the surrounding YOLO model still uses AMP.
        with torch.autocast(device_type=x.device.type, enabled=False):
            bias = None if self.conv.bias is None else self.conv.bias.float()
            y = deform_conv2d(x.float(), offset.float(), self.conv.weight.float(), bias,
                              self.conv.stride, self.conv.padding, self.conv.dilation,
                              mask.float())
        return self.act(self.bn(y.to(x.dtype)))


def _replace_3x3(module, prefix=''):
    replaced = []
    for name, child in list(module.named_children()):
        path = f'{prefix}.{name}' if prefix else name
        if type(child) is Conv and child.conv.kernel_size == (3, 3):
            setattr(module, name, DCNv2Conv(child))
            replaced.append(path)
        else:
            replaced.extend(_replace_3x3(child, path))
    return replaced


class C3k2DCNv2(C3k2):
    """C3k2 with all internal 3x3 Conv wrappers replaced; 1x1 paths preserved."""

    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, attn=False, g=1, shortcut=True):
        super().__init__(c1, c2, n, c3k, e, attn, g, shortcut)
        self.dcn_replaced_paths = _replace_3x3(self)
        if not self.dcn_replaced_paths:
            raise ValueError('C3k2DCNv2 did not replace any 3x3 convolutions')
