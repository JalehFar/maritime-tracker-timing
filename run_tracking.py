"""One-pass tracking and optional scoring for a paired image sequence."""
import csv
import json
from pathlib import Path
import cv2
import numpy as np

from tracking.geometry import Rig

ROOT=Path(__file__).resolve().parent
MODELS=('uetrack-rgb','uetrack-rgbt','coast','paper-candidate','vipt','sdstrack')
EXT={'.png','.jpg','.jpeg','.bmp','.tif','.tiff'}

def images(folder):
    entries=sorted(p for p in folder.iterdir() if p.suffix.lower() in EXT)
    if not entries:
        raise ValueError(f'No images in {folder}.')
    return entries

def pixels(path):
    img=cv2.imread(str(path),cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f'Unreadable image {path.name}.')
    return cv2.cvtColor(img,cv2.COLOR_BGR2RGB)

def sequence(folder):
    manifest=folder/'sequence.json'
    spec=json.loads(manifest.read_text()) if manifest.is_file() else {}
    names=spec.get('rgb','rgb'),spec.get('thermal','thermal')
    rgb=images(folder/names[0])
    thermal=images(folder/names[1]) if (folder/names[1]).is_dir() else None
    if thermal is not None and len(rgb)!=len(thermal):
        raise ValueError('RGB and thermal need the same number of frames.')
    rig_path=folder/spec.get('calibration','calibration.json')
    rig=Rig(json.loads(rig_path.read_text())) if rig_path.is_file() else None
    init=spec.get('initial_box')
    if init is None:
        init=json.loads((folder/'initial_box.json').read_text())
    b=np.asarray(init,dtype=np.float32)
    if b.shape!=(4,) or not np.isfinite(b).all() or (b[2:]<=0).any():
        raise ValueError('Initial box must contain finite x, y, positive width and height.')
    ids=spec.get('frame_ids',list(range(1,len(rgb)+1)))
    if len(ids)!=len(rgb) or len(set(ids))!=len(ids) or any(type(i) is not int for i in ids):
        raise ValueError('Supply one distinct integer frame ID per image.')
    return rgb,thermal,rig,b,ids

def metric_table(pred, ids, gt_file):
    if not gt_file.is_file():
        return dict(scored_frames=0,note='Provide gt.csv to compute tracking metrics.')
    frame_map={frame:i for i,frame in enumerate(ids)}
    positions=[];truth=[];seen=set()
    with gt_file.open(newline='') as stream:
        for row in csv.DictReader(stream):
            frame=int(row['frame'])
            if frame not in frame_map or frame in seen:
                raise ValueError('Ground truth has an unknown or duplicate frame ID.')
            seen.add(frame)
            if int(row.get('scored','1'))!=1:
                continue
            b=np.array([float(row[k]) for k in ('x','y','w','h')])
            if not np.isfinite(b).all() or (b[2:]<=0).any():
                raise ValueError('Every scored box must be finite and positive.')
            positions.append(frame_map[frame]);truth.append(b)
    if not positions:
        return dict(scored_frames=0)
    pt,gt=pred[positions].astype(float),np.stack(truth)
    valid=np.isfinite(pt).all(1)&(pt[:,2:]>0).all(1)
    safe=np.where(valid[:,None],pt,0.)
    inter=np.maximum(0,np.minimum(safe[:,:2]+safe[:,2:],gt[:,:2]+gt[:,2:])-np.maximum(safe[:,:2],gt[:,:2])).prod(1)
    union=safe[:,2:].prod(1)+gt[:,2:].prod(1)-inter
    iou=np.clip(inter/np.maximum(union,1e-16),0,1)
    delta=(safe[:,:2]+safe[:,2:]/2)-(gt[:,:2]+gt[:,2:]/2)
    normal=np.where(valid,np.linalg.norm(delta/gt[:,2:],axis=1),np.inf)
    pix=np.where(valid,np.linalg.norm(delta,axis=1),np.inf)
    return dict(scored_frames=len(gt),missing_boxes=int((~valid).sum()),AUC=100*float((iou[:,None]>np.arange(21)/20).mean()),
                P20=100*float((pix<=20).mean()),PNorm=100*float((normal[:,None]<=np.arange(51)/100).mean()),
                SR50=100*float((iou>=.5).mean()),SR75=100*float((iou>=.75).mean()))

def write_boxes(path, ids, pred):
    with path.open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(('frame','x','y','w','h'))
        for i,b in zip(ids,pred,strict=True):
            writer.writerow([i,*map(float,b)] if np.isfinite(b).all() else [i,'','','',''])
