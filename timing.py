"""Measure batch-one inference and coordinate agreement in isolated processes."""
import argparse
import csv
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
SEGMENTATION_MODELS = ('sam2', 'efficienttam', 'edgetam')
MODELS = ('uetrack-rgb', 'uetrack-rgbt', 'coast', 'paper-candidate', 'vipt', 'sdstrack', *SEGMENTATION_MODELS)
WARMUP=100
MEASURED=1000
FIELDS=('tracker','scope','device','jetpack','cuda','tensorrt','torch','power_mode','jetson_clocks',
        'batch','warmup','iterations','median_ms','p90_ms','fps','peak_allocated_mib','peak_reserved_mib',
        'max_reference_px','missing_box_mismatches','reference_status','error')

def run_cmd(*args):
    try:
        p=subprocess.run(args,capture_output=True,text=True,timeout=10)
        return p.stdout.strip() if p.returncode==0 else p.stderr.strip()
    except (OSError,subprocess.TimeoutExpired):
        return ''

def environment(device):
    import torch
    try:
        trt=importlib.metadata.version('tensorrt')
    except importlib.metadata.PackageNotFoundError:
        trt=run_cmd('dpkg-query','-W','-f=${Version}','tensorrt') or 'unavailable'
    power=run_cmd('nvpmodel','-q')
    clocks=run_cmd('jetson_clocks','--show')
    pairs=re.findall(r'MinFreq\s*[=:]\s*(\d+).*?MaxFreq\s*[=:]\s*(\d+)',clocks,re.I)
    domains=(any('gpu' in line.lower() and 'minfreq' in line.lower() for line in clocks.splitlines()),
             any('emc' in line.lower() and 'minfreq' in line.lower() for line in clocks.splitlines()))
    if pairs and any(x!=y for x,y in pairs):
        locked='off (limits differ)'
    elif pairs and all(domains):
        locked='on (reported min and max match)'
    else:
        locked='unavailable'
    hardware = torch.cuda.get_device_name(0) if device == 'cuda' else (
        run_cmd('sysctl', '-n', 'machdep.cpu.brand_string') if platform.system() == 'Darwin'
        else platform.processor()
    )
    if not hardware and Path('/proc/cpuinfo').is_file():
        model = re.search(r'^model name\s*:\s*(.+)$', Path('/proc/cpuinfo').read_text(), re.M)
        hardware = model.group(1).strip() if model else ''
    return dict(device=f'{device.upper()} / {hardware or platform.machine()}',
                jetpack=run_cmd('dpkg-query','-W','-f=${Version}','nvidia-jetpack') or 'unavailable',
                cuda=torch.version.cuda or 'unavailable',tensorrt=trt,torch=torch.__version__,
                power_mode=power.replace('\n',' / ') or 'unavailable',jetson_clocks=locked,
                raw_jetson_clocks=clocks,l4t=Path('/etc/nv_tegra_release').read_text().strip() if Path('/etc/nv_tegra_release').is_file() else '')

def measure(scope, op, device, prepare=lambda _: None):
    import numpy as np
    import torch

    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    times = []
    for i in range(WARMUP + MEASURED):
        prepare(i)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        op(i)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        if i >= WARMUP:
            times.append(time.perf_counter() - start)
    return dict(scope=scope, median_ms=1000 * float(np.median(times)),
                p90_ms=1000 * float(np.percentile(times, 90)), fps=len(times) / sum(times),
                peak_allocated_mib=(torch.cuda.max_memory_allocated(device) / 2**20 if device.type == 'cuda' else ''),
                peak_reserved_mib=(torch.cuda.max_memory_reserved(device) / 2**20 if device.type == 'cuda' else ''))


def segmentation_benchmark(args, device, images, first, ids):
    from contextlib import nullcontext
    import numpy as np
    import torch
    from fetch_weights import verify
    from tracking.segmentation import PRESETS, SegmentationTracker

    checkpoint = verify(args.weights, PRESETS[args.worker][0])
    precision = torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()
    with torch.inference_mode(), precision:
        tracker = SegmentationTracker(args.worker, args.author_root, checkpoint, device, images, first)
        stats = []
        if not (args.check_only or args.reference_write):
            for scope, prepared in (('network-only', True), ('end-to-end', False)):
                def prepare(i):
                    if i % (len(ids) - 1) == 0:
                        tracker.reset(prepared=prepared)

                def operation(i):
                    return tracker.step(i % (len(ids) - 1) + 1, box=not prepared)

                stats.append(measure(scope, operation, device, prepare))
        tracker.reset(prepared=False)
        boxes = np.full((len(ids), 4), np.nan, dtype=np.float32)
        boxes[0] = first
        for i in range(1, len(ids)):
            boxes[i] = tracker.step(i, box=True)
    return complete_rows(args, stats, ids, boxes)


def complete_rows(a, stats, ids, boxes):
    import numpy as np
    import torch

    reference = a.reference / f'{a.worker}.csv'
    if a.check_only:
        print(f'Usable boxes: {np.isfinite(boxes).all(1).sum()}/{len(ids)}')
        return []
    if a.reference_write:
        if 'A5000' not in torch.cuda.get_device_name(0):
            raise RuntimeError('Reference generation requires an A5000.')
        from run_tracking import write_boxes
        reference.parent.mkdir(parents=True, exist_ok=True)
        write_boxes(reference, ids, boxes)
        return []
    if reference.is_file():
        with reference.open(newline='') as file:
            rows = list(csv.DictReader(file))
        if [int(row['frame']) for row in rows] != ids:
            raise ValueError('Reference frame indices differ from the timing sequence.')
        expected = np.array([[float(row[key]) if row[key] else np.nan for key in ('x', 'y', 'w', 'h')] for row in rows])
        actual_mask, expected_mask = np.isfinite(boxes).all(1), np.isfinite(expected).all(1)
        overlap = actual_mask & expected_mask
        difference = float(np.abs(boxes[overlap] - expected[overlap]).max()) if overlap.any() else ''
        mismatches = int((actual_mask != expected_mask).sum())
        status = 'compared'
    else:
        status, difference, mismatches = 'A5000 reference unavailable', '', ''
    return [dict(**row, max_reference_px=difference, missing_box_mismatches=mismatches,
                 reference_status=status, error=None) for row in stats]


def benchmark(args):
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F
    from fetch_weights import verify
    from run_tracking import pixels,sequence
    from tracking.geometry import window,inside
    from tracking.models import MatchingTracker,CONFIG
    from tracking.candidate import MeasurementTracker,bounds,spectra,fft_input
    a=args
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    if a.device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable in this PyTorch installation. Use --device cpu or install a compatible CUDA build.')
    device=torch.device(a.device)
    clip=sequence(a.sequence)
    rgb,thermal,rig,first,ids=clip
    color=[pixels(p) for p in rgb]
    if len(ids) < 2:
        raise ValueError('The timing sequence needs at least two frames.')
    if a.worker in SEGMENTATION_MODELS:
        return segmentation_benchmark(a, device, color, first, ids)
    ir=[pixels(p) for p in thermal]
    proposed=a.worker=='paper-candidate'
    special=a.worker in ('coast','paper-candidate')
    name='uetrack-rgbt' if special else a.worker
    verify(a.weights,'coast_11.pt' if special else CONFIG[name][2])
    if CONFIG[name][0]=='uetrack':
        verify(a.weights,'uetrack_text.json')
    amp=torch.bfloat16 if proposed and device.type=='cuda' else None
    t=MatchingTracker(name,a.author_root,a.weights,device,extra_weights='coast_11.pt' if special else None,raw_maps=proposed,precision=amp)
    model=None
    h,w=color[0].shape[:2]
    if proposed:
        model=MeasurementTracker().to(device).eval()
        model.load_state_dict(torch.load(verify(a.weights,'quality_11.pt'),map_location='cpu',weights_only=True),strict=True)
        assert sum(p.numel() for p in model.parameters())==17103
        mode=torch.zeros(1,device=device,dtype=torch.long)
        shape=torch.tensor([[w,h]],device=device,dtype=torch.float32)
        scale=shape.view(1,1,1,2)/shape.new_tensor([640.,448.])
        xx,yy=np.meshgrid((np.arange(640)+.5)*w/640-.5,(np.arange(448)+.5)*h/448-.5)
        uv=rig.forward(np.stack((xx,yy),axis=-1).reshape(-1,2))
        good=inside(uv,ir[0].shape).reshape(448,640).astype(np.uint8)*255
        rm=cv2.convertMaps(uv.reshape(448,640,2).astype(np.float32),None,cv2.CV_16SC2)
    def scene(i):
        p=np.empty((1,5,448,640),np.uint8)
        p[0,:3]=cv2.resize(color[i],(640,448),interpolation=cv2.INTER_AREA).transpose(2,0,1)
        cv2.remap(cv2.cvtColor(ir[i],cv2.COLOR_RGB2GRAY),*rm,cv2.INTER_LINEAR,dst=p[0,3])
        p[0,4]=good
        return fft_input(torch.as_tensor(p,device=device))
    def displacement(a,b):
        values=spectra(a,b)
        values[...,:2]*=scale
        return values
    state=previous=init_size=None
    def reset():
        nonlocal state,previous,init_size
        t.init(color[0],ir[0] if t.uses_ir else None,first,rig)
        if proposed:
            state=torch.tensor(first[None],device=device)
            state[:,:2]+=state[:,2:]*.5
            init_size=state[:,2:].clone()
            previous=scene(0)

    def decode(search,context,motion):
        maps=t.maps(search)
        if not proposed:
            return maps
        xy=torch.cat([maps[k].float() for k in ('score_map','offset_map','size_map')]+[F.avg_pool2d(search[:,6:7],16)],1)
        return model(xy,context,context,init_size,motion,shape,mode)[0]

    def step(i):
        nonlocal previous,state
        if not proposed:
            return t.step(color[i],ir[i] if t.uses_ir else None)
        current=scene(i)
        motion=displacement(previous,current)
        prev=t.state.copy()
        cx,side=window(prev,t.search_factor)
        x=t.patch(color[i],ir[i],cx,side,t.search_size)
        state=bounds(decode(x,state,motion),shape)
        previous=current
        coords=torch.cat((state[:,:2]-.5*state[:,2:],state[:,2:]),1)
        t.state=coords[0].cpu().numpy()
        return t.state.copy()

    with torch.inference_mode():
        reset()
        claimed=state
        dx=displacement(previous,scene(1)) if proposed else None
        cx,side=window(first,t.search_factor)
        x=t.patch(color[1],ir[1] if t.uses_ir else None,cx,side,t.search_size)
        stats=[] if (a.reference_write or a.check_only) else [measure('network-only',lambda _:decode(x,claimed,dx),device)]
        reset()
        def index(k):
            return k%(len(ids)-1)+1
        def prepare(k):
            if index(k)==1:
                reset()
        if not (a.reference_write or a.check_only):
            stats.append(measure('end-to-end',lambda k:step(index(k)),device,prepare))
        reset()
        boxes=np.full((len(ids),4),np.nan,dtype=np.float32)
        boxes[0]=first
        for i in range(1,len(ids)):
            p=step(i)
            if p is None:
                break
            boxes[i]=p
    return complete_rows(a, stats, ids, boxes)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--author-root',type=Path,required=True)
    parser.add_argument('--weights',type=Path,default=ROOT/'weights')
    parser.add_argument('--reference',type=Path,default=ROOT/'reference')
    parser.add_argument('--out',type=Path,default=ROOT)
    parser.add_argument('--sequence',type=Path,default=ROOT/'sample')
    parser.add_argument('--device',choices=('auto','cuda','cpu'),default='auto')
    parser.add_argument('--worker',choices=MODELS)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=MODELS,
                        help='Run only these models. The default runs all nine.')
    parser.add_argument('--reference-write',action='store_true')
    parser.add_argument('--check-only',action='store_true')
    a=parser.parse_args()
    if a.device == 'auto':
        import torch
        a.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if a.reference_write and a.device != 'cuda':
        parser.error('--reference-write requires an RTX A5000 on CUDA')
    if a.worker:
        data=benchmark(a)
        print(json.dumps(data,allow_nan=False))
        return
    rows=[]
    for name in a.models:
        command=[sys.executable,str(Path(__file__).resolve()),*sys.argv[1:],'--worker',name]
        job=subprocess.run(command,capture_output=True,text=True)
        if job.returncode==0:
            try:
                data=json.loads(job.stdout.splitlines()[-1])
            except (ValueError,IndexError):
                data=[]
        else:
            data=[]
        if job.returncode!=0 or (not data and not (a.reference_write or a.check_only)):
            err=next((x for x in reversed(job.stderr.splitlines()) if x),'Worker produced no receipt.')
            data=[dict(scope=s,error=err,reference_status='unavailable') for s in ('network-only','end-to-end')]
        for v in data:
            rows.append(dict(tracker=name,batch=1,warmup=WARMUP,iterations=MEASURED,**v))
    a.out.mkdir(parents=True,exist_ok=True)
    if a.reference_write or a.check_only:
        failures=[row['tracker'] for row in rows if row.get('error')]
        if failures:
            problems='; '.join(dict.fromkeys(f"{row['tracker']}: {row['error']}" for row in rows if row.get('error')))
            raise SystemExit(problems)
        return
    env=environment(a.device)
    rows=[dict(**env,**r) for r in rows]
    with (a.out/'JETSON_RESULTS.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS,extrasaction='ignore')
        writer.writeheader();writer.writerows(rows)
    def show(value):
        if value is None or value=='':
            return '—'
        return f'{value:.4f}' if isinstance(value,float) else str(value).replace('|','/')
    metrics=['tracker','scope','median_ms','p90_ms','fps','peak_allocated_mib','peak_reserved_mib','max_reference_px',
             'missing_box_mismatches','reference_status','error']
    lines=['# Tracker timing results','',
           *(f"- {k} = {show(env[k])}" for k in ('device','jetpack','cuda','tensorrt','torch','power_mode','jetson_clocks','l4t')),
           '',f'Batch 1, {WARMUP} warm-up updates, {MEASURED} measured updates per timing scope.',
           '', '| '+' | '.join(k.replace('_',' ') for k in metrics)+' |','|'+'---|'*len(metrics)]
    lines.extend('| '+' | '.join(show(r.get(k)) for k in metrics)+' |' for r in rows)
    (a.out/'JETSON_RESULTS.md').write_text('\n'.join(lines)+'\n')
    if any(r.get('error') for r in rows):
        raise SystemExit(2)

if __name__=='__main__':
    main()
