"""Small offset predictor with IR-only subpixel resampling before the main stem."""
import torch
from torch import nn
from torch.nn import functional as F


def warp(inputs, shift):
    with torch.autocast(device_type=inputs.device.type,enabled=False):
        return warp_float(inputs,shift)


def warp_float(inputs, shift):
    x=inputs.float()
    b,_,h,w=x.shape
    # Positive shift moves the IR image right and down in normalized crop units.
    identity=x.new_zeros((b,2,3))
    identity[:,0,0]=1
    identity[:,1,1]=1
    affine=torch.cat((identity[:,:,:2],(-2*shift.float()).unsqueeze(-1)),dim=-1)
    grid=F.affine_grid(affine,(b,4,h,w),align_corners=False)
    m=x[:,6:7]
    norm=F.grid_sample(m,grid,mode="bilinear",align_corners=False)
    weighted=F.grid_sample(x[:,3:6]*m,grid,mode="bilinear",align_corners=False)
    support=F.grid_sample(m,grid,mode="nearest",align_corners=False)
    thermal=torch.where(support>0,weighted/norm.clamp_min(1e-6),x[:,:3])
    return torch.cat((x[:,:3],thermal,support),dim=1)


class ShiftStem(nn.Module):
    def __init__(self, stem):
        super().__init__()
        self.stem=stem
        channels=stem.out_channels
        self.head=nn.Sequential(nn.Conv2d(channels,16,1,stride=2),nn.GELU(),
                                nn.Conv2d(16,2,3,stride=2,padding=1),nn.AdaptiveAvgPool2d(1)).to(stem.weight)
        nn.init.zeros_(self.head[2].weight)
        nn.init.zeros_(self.head[2].bias)

    def forward(self, inputs):
        first=self.stem(inputs)
        offset=self.head(first).flatten(1).float()
        return self.stem(warp(inputs,offset))


def install_input_module(net):
    patch=net.encoder.body.patch_embed
    patch.proj=ShiftStem(patch.proj)
    return patch.proj

