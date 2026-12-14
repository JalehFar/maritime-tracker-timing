"""Native RGB box geometry and thermal sampling."""
import math
from functools import lru_cache

import cv2
import numpy as np


def window(box, factor):
    x, y, w, h = np.asarray(box, dtype=float)
    side = math.ceil(factor * math.sqrt(max(1., w*h)))
    return np.array([x+w/2, y+h/2]), side


def inside(points, shape):
    h, w = shape[:2]
    return np.isfinite(points).all(axis=-1) & (points >= 0).all(axis=-1) & (points <= [w-1, h-1]).all(axis=-1)


class Rig:
    """Map native RGB pixels into native thermal pixels."""
    def __init__(self, data):
        self.data = data
        rotation = data.get('rotvec_ir_from_left')
        if rotation is not None:
            self.rotation = cv2.Rodrigues(np.asarray(rotation, dtype=float))[0]
            self.source_k = np.asarray(data['rgb_intrinsics'], dtype=float)
            self.source_d = np.asarray(data['rgb_distortion'], dtype=float)
            self.dest_k = np.asarray(data['thermal_intrinsics'], dtype=float)
            self.dest_d = np.asarray(data['thermal_distortion'], dtype=float)
        else:
            self.rotation = None
            self.matrix = np.asarray(data['H_rgb_to_ir'], dtype=float)
            if self.matrix.shape != (3,3) or not np.isfinite(self.matrix).all():
                raise ValueError('Expected a finite 3×3 RGB-to-thermal matrix.')

    def forward(self, points):
        points = np.ascontiguousarray(points, dtype=np.float64)
        if self.rotation is not None:
            criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-13)
            rays = cv2.undistortPointsIter(points.reshape(-1,1,2), self.source_k, self.source_d, None, None, criteria)
            rays = np.column_stack((rays.reshape(-1,2), np.ones(len(points))))
            projected, _ = cv2.projectPoints(rays @ self.rotation.T, np.zeros(3), np.zeros(3), self.dest_k, self.dest_d)
            return projected.reshape(-1,2)
        homogeneous = points @ self.matrix[:,:2].T + self.matrix[:,2]
        with np.errstate(divide='ignore',invalid='ignore'):
            linear = homogeneous[:,:2] / homogeneous[:,2:]
        k1 = self.data.get('k1',self.data.get('k_radial',0.))
        k2 = self.data.get('k2',0.)
        if k1 or k2:
            center = np.asarray(self.data.get('center',[319.5,255.5]))
            delta = linear - center
            r2 = np.sum((delta/320.)**2,axis=1)
            linear = center + delta * (1+k1*r2+k2*r2**2)[:,None]
        return linear


@lru_cache(maxsize=8)
def offsets(size):
    axis=np.arange(size,dtype=float)+.5
    return np.meshgrid(axis,axis)


def crops(rgb, thermal, center, span, size, rig):
    scale=size/span
    shift=(size-1)/2-scale*center
    transform=np.array([[scale,0,shift[0]],[0,scale,shift[1]]],dtype=np.float32)
    color=cv2.warpAffine(rgb,transform,(size,size),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    if thermal is None:
        return color,None,None
    xx,yy=offsets(size)
    origin=center-span/2+.5
    grid=np.stack((origin[0]+xx*span/size-.5,origin[1]+yy*span/size-.5),axis=-1)
    mapped=rig.forward(grid.reshape(-1,2)).reshape(grid.shape)
    supported=inside(grid,rgb.shape)&inside(mapped,thermal.shape)
    mapped=np.where(np.isfinite(mapped),mapped,-1).astype(np.float32)
    ir=cv2.remap(thermal,mapped[...,0],mapped[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    return color,np.where(supported[...,None],ir,color),supported
