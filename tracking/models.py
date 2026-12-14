"""Thin inference adapters for locally installed author implementations."""
from contextlib import nullcontext
import importlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

from .geometry import crops, window

CONFIG={
    'uetrack-rgb':('uetrack','uetrack_base','uetrack_rgb_11.pt'),
    'uetrack-rgbt':('uetrack','uetrack_base','uetrack_rgbt_11.pt'),
    'vipt':('vipt','deep_rgbt','vipt_11.pt'),
    'sdstrack':('sdstrack','cvpr2024_rgbt','sdstrack_11.pt'),
}
THERMAL={'uetrack-rgbt','vipt','sdstrack'}


class MatchingTracker:
    def __init__(self,name,author_root,weights,device, *, extra_weights=None, raw_maps=False, precision=None):
        self.device=torch.device(device)
        self.name=name
        self.raw_maps=raw_maps
        self.precision=precision
        self.uses_ir=name!='uetrack-rgb'
        setup=CONFIG['uetrack-rgbt'] if extra_weights else CONFIG[name]
        family,preset,filename=setup
        source=author_root/family
        if not (source/'lib').is_dir():
            raise FileNotFoundError(f'Provide the pinned author checkout for {family}.')
        # Author projects use the same top-level package name. Run one tracker per process.
        sys.path.insert(0,str(source.resolve()))
        config=importlib.import_module(f'lib.config.{family}.config')
        config.update_config_from_file(str(source/'experiments'/family/f'{preset}.yaml'))
        cfg=config.cfg
        self.ue=family=='uetrack'
        in_channels=7 if extra_weights else 6 if self.uses_ir else 3
        state=torch.load(weights/(extra_weights or filename),map_location='cpu',weights_only=True)
        if self.ue:
            clip_source=author_root/'clip'
            if clip_source.is_dir():
                sys.path.insert(0,str(clip_source.resolve()))
            from lib.models.uetrack import encoder
            from lib.models.uetrack.uetrack import UETrack, build_decoder
            with patch.object(encoder,'is_main_process',lambda:False):
                backbone=encoder.build_encoder(cfg)
            old=backbone.body.patch_embed.proj
            if old.in_channels!=in_channels:
                backbone.body.patch_embed.proj=torch.nn.Conv2d(
                    in_channels,old.out_channels,old.kernel_size,old.stride,old.padding,old.dilation,
                    bias=old.bias is not None)
            text=torch.tensor(json.loads((weights/'uetrack_text.json').read_text()),device=self.device)
            placeholder=torch.nn.Identity()
            placeholder.textencoder_dim=text.shape[-1]
            net=UETrack(placeholder,backbone,build_decoder(cfg,backbone),None,
                        num_frames=cfg.DATA.SEARCH.NUMBER,num_template=cfg.DATA.TEMPLATE.NUMBER,
                        decoder_type=cfg.MODEL.DECODER.TYPE)
            if extra_weights:
                from .extra import install_input_module
                install_input_module(net)
            net.encoder.load_state_dict(state['model']['encoder'],strict=True)
            net.decoder.load_state_dict(state['model']['decoder'],strict=True)
            self.text=text
            self.task=torch.full((1,),3,device=self.device,dtype=torch.long)
            self.template_size,self.search_size,self.template_factor,self.search_factor=112,224,2.,4.
        else:
            module=importlib.import_module(f'lib.models.{family}')
            builder=module.build_viptrack if name=='vipt' else module.build_sdstrack
            net=builder(cfg,training=False)
            net.load_state_dict(state['net'],strict=True)
            self.template_size,self.search_size=cfg.TEST.TEMPLATE_SIZE,cfg.TEST.SEARCH_SIZE
            self.template_factor,self.search_factor=cfg.TEST.TEMPLATE_FACTOR,cfg.TEST.SEARCH_FACTOR
        from lib.test.utils.hann import hann2d
        from lib.utils.box_ops import clip_box
        self.clip_box=clip_box
        self.cfg=cfg
        self.channels=in_channels
        self.net=net.to(self.device).eval()
        stride=16 if self.ue else cfg.MODEL.BACKBONE.STRIDE
        self.hann=hann2d(torch.tensor([self.search_size//stride]*2).long(),centered=True).to(self.device)
        m=[.485,.456,.406]*(1 if in_channels==3 else 2)
        s=[.229,.224,.225]*(1 if in_channels==3 else 2)
        self.mean=torch.tensor(m,device=self.device)[None,:,None,None]
        self.std=torch.tensor(s,device=self.device)[None,:,None,None]
        self.network_time=None

    def patch(self,rgb,ir,center,extent,size):
        r,t,support=crops(rgb,ir if self.uses_ir else None,center,extent,size,self.rig)
        patch=np.concatenate((r,t),axis=2) if t is not None else r
        x=torch.as_tensor(patch,device=self.device).permute(2,0,1)[None].float()
        x=(x/255-self.mean)/self.std
        if self.channels==7:
            x=torch.cat((x,torch.as_tensor(support,device=self.device)[None,None].float()),dim=1)
        return x

    @torch.inference_mode()
    def init(self,rgb,ir,box,rig):
        self.state=np.asarray(box,dtype=np.float32)
        self.rig=rig
        if self.uses_ir and (rig is None or ir is None):
            raise ValueError('This tracker requires paired thermal frames and an RGB-to-thermal calibration.')
        center,extent=window(self.state,self.template_factor)
        self.template=self.patch(rgb,ir,center,extent,self.template_size)
        if self.ue:
            wh=self.state[2:]*np.float32(self.template_size/extent)
            mid=np.float32((self.template_size-1)*.5)
            b=np.r_[mid-wh/2,wh]/np.float32(self.template_size-1)
        else:
            b=np.r_[.5+(self.state[:2]-center)/extent,self.state[2:]/extent].astype(np.float32)
        self.annotation=torch.as_tensor(b[None],device=self.device,dtype=torch.float32)
        self.mask=None
        if not self.ue and self.cfg.MODEL.BACKBONE.CE_LOC:
            from lib.utils.ce_utils import generate_mask_cond
            self.mask=generate_mask_cond(self.cfg,1,self.device,self.annotation)

    def maps(self, search):
        amp=torch.autocast(self.device.type,dtype=self.precision) if self.precision else nullcontext()
        with amp:
            if self.ue:
                tokens,_,_=self.net.forward_encoder([self.template],[search],[self.annotation],self.text,self.task)
                return self.net.forward_decoder(tokens)
            kwargs={'infer':True} if self.name=='sdstrack' else {}
            return self.net(template=self.template,search=search,ce_template_mask=self.mask,**kwargs)

    def pick(self,maps):
        head=self.net.decoder if self.ue else self.net.box_head
        score=maps['score_map'] if self.raw_maps else maps['score_map']*self.hann
        boxes=head.cal_bbox(score,maps['size_map'],maps['offset_map']).reshape(-1,4)
        return boxes[0] if self.ue else boxes.mean(0)

    @torch.inference_mode()
    def step(self,rgb,ir):
        center,extent=window(self.state,self.search_factor)
        search=self.patch(rgb,ir,center,extent,self.search_size)
        raw=self.pick(self.maps(search)).cpu().numpy()
        mapped=np.r_[center+(raw[:2]-.5*raw[2:]-.5)*extent,raw[2:]*extent].astype(np.float32)
        if not np.isfinite(mapped).all():
            raise ValueError('Tracking coordinates became nonfinite.')
        self.state=np.asarray(self.clip_box(mapped.tolist(),*rgb.shape[:2],margin=1 if self.ue else 10),dtype=np.float32)
        return self.state.copy()

