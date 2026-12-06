"""Offline, balanced 6 morphology x 4 drift paired AFM dataset generator."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import shutil
import time
import zipfile

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
CFG = None
DEST = None


def sha_file(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()


def seed_for(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(map(str,parts)).encode()).digest()[:8],'little')


def write_json(p,value):
    Path(p).parent.mkdir(parents=True,exist_ok=True)
    tmp=Path(str(p)+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)


def save_npz(path, **arrays):
    tmp=Path(str(path)+'.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
        for key,array in arrays.items():
            buf=io.BytesIO();np.save(buf,np.asarray(array),allow_pickle=False)
            archive.writestr(key+'.npy',buf.getvalue())
    tmp.replace(path)


def coverage(distance, edge):
    v=np.clip(.5-distance/edge,0,1)
    return v*v*(3-2*v)


def texture(shape,rng,dx,dy,length):
    fy=np.fft.fftfreq(shape[0],d=dy)[:,None]
    fx=np.fft.rfftfreq(shape[1],d=dx)[None,:]
    f=np.exp(-2*np.pi**2*length**2*(fx*fx+fy*fy))
    z=np.fft.irfft2(np.fft.rfft2(rng.normal(size=shape))*f,s=shape)
    z-=z.mean();z/=max(float(z.std()),1e-12)
    return z.astype(np.float32)


def varied_parameters(kind,rng,angle):
    ranges=CFG['shape_parameter_ranges'][kind]
    scale=float(rng.uniform(*ranges['fov_scale']))
    base=500 if kind=='epitaxial_fin' else 10000 if kind in ('filled_contacts','cu_via_dishing') else 1000
    width=base*scale;height=width*float(rng.uniform(.95,1.05))
    if kind=='grating':width*=.933;height*=1.046
    p=dict(kind=kind,angle_deg=float(angle),fov_nm=[width,height],surface_rms_nm=float(rng.uniform(*ranges['surface_rms_nm'])))
    if kind=='grating':
        p.update(pitch_nm=float(rng.uniform(*ranges['pitch_nm'])),depth_nm=float(rng.uniform(*ranges['depth_nm'])),edge_nm=float(rng.uniform(*ranges['edge_nm'])),edge_roughness_nm=float(rng.uniform(.25,.9)))
        p['width_nm']=p['pitch_nm']*float(rng.uniform(*ranges['width_fraction_of_pitch']))
    elif kind=='finfet':
        p.update(width_nm=float(rng.uniform(*ranges['width_nm'])),height_nm=float(rng.uniform(*ranges['height_nm'])),pitch_nm=float(rng.uniform(*ranges['pitch_nm'])),edge_nm=float(rng.uniform(2.5,4.5)),fins_per_group=4)
        p['centers_x_nm']=(np.array([.165,.5,.835])*width+rng.uniform(-8,8,3)).tolist()
        p['centers_y_nm']=(np.array([.16,.5,.84])*height+rng.uniform(-8,8,3)).tolist()
        p['lengths_nm']=(height*rng.uniform(.21,.28,3)).tolist()
    elif kind=='epitaxial_fin':
        p.update(width_nm=float(rng.uniform(*ranges['width_nm'])),height_nm=float(rng.uniform(*ranges['height_nm'])),edge_nm=float(rng.uniform(3,5)),pitch_nm=width/5)
        gap=float(rng.uniform(*ranges['inter_loop_gap_nm']))
        p['radius_nm']=(p['pitch_nm']-p['width_nm']-gap)/2
        p['arch_center_y_nm']=height*float(rng.uniform(.68,.79))
    elif kind=='photoresist_trench':
        p.update(width_nm=float(rng.uniform(*ranges['width_nm'])),depth_nm=float(rng.uniform(*ranges['depth_nm'])),edge_nm=float(rng.uniform(*ranges['edge_nm'])),edge_roughness_nm=float(rng.uniform(.3,1.2)))
    elif kind=='filled_contacts':
        p.update(diameter_nm=float(rng.choice(ranges['diameter_modes_nm'])*rng.uniform(.95,1.05)),pitch_nm=float(rng.uniform(*ranges['pitch_nm'])),depth_nm=float(rng.uniform(*ranges['recess_nm'])),edge_nm=float(rng.uniform(35,80)))
    else:
        p.update(diameter_nm=float(rng.uniform(*ranges['diameter_nm'])),pitch_nm=float(rng.uniform(*ranges['pitch_nm'])),depth_nm=float(rng.uniform(*ranges['dishing_nm'])),edge_nm=float(rng.uniform(40,80)),rolloff_nm=float(rng.uniform(*ranges['rolloff_nm'])),edge_recess_nm=float(rng.uniform(.2,.5)))
        p['diameter_nm']=min(p['diameter_nm'],p['pitch_nm']*.78)
    return p


def render_parent(p,rng):
    rows,cols=CFG['shape'];width,height=p['fov_nm'];dx=width/cols;dy=height/rows
    pad=int(np.ceil(CFG['surface_padding_nm']/dx))+3
    xx=(np.arange(cols+2*pad,dtype=np.float32)-pad+.5)*dx-width/2
    yy=(np.arange(rows,dtype=np.float32)+.5)*dy-height/2
    x,y=np.meshgrid(xx,yy);theta=np.deg2rad(p['angle_deg'])
    cs,sn=float(np.cos(theta)),float(np.sin(theta));u=x*cs+y*sn;v=-x*sn+y*cs
    z=np.zeros_like(u);kind=p['kind'];edge=p['edge_nm']
    if kind=='grating':
        phase=float(rng.uniform(0,p['pitch_nm']))
        idx=np.floor((u+phase)/p['pitch_nm']+.5).astype(np.int32)
        low=int(idx.min());lookup=idx-low;n=int(idx.max())-low+1
        phases=rng.uniform(0,2*np.pi,(3,n))
        bend=sum(w*np.sin(2*np.pi*v/(height*scale)+phases[k][lookup]) for k,(w,scale) in enumerate(zip((.55,.3,.15),(.23,.081,.033))))*p['edge_roughness_nm']
        centers=idx*p['pitch_nm']-phase+bend
        widths=p['width_nm']*rng.uniform(.97,1.03,n)[lookup]
        depths=p['depth_nm']*rng.uniform(.98,1.02,n)[lookup]
        z=-depths*coverage(np.abs(u-centers)-widths/2,edge)
    elif kind=='finfet':
        cx=np.asarray(p['centers_x_nm'])-width/2;cy=np.asarray(p['centers_y_nm'])-height/2
        gx=np.argmin(abs(u[None,:,:]-cx[:,None,None]),axis=0)
        gy=np.argmin(abs(v[None,:,:]-cy[:,None,None]),axis=0)
        fi=np.clip(np.rint((u-cx[gx])/p['pitch_nm']+1.5),0,3).astype(np.int32)
        centers=cx[gx]+(fi-1.5)*p['pitch_nm']
        widths=p['width_nm']*rng.uniform(.97,1.03,(3,3,4))[gy,gx,fi]
        lengths=np.asarray(p['lengths_nm'])[gy]
        distance=np.hypot(u-centers,np.maximum(np.abs(v-cy[gy])-(lengths-widths)/2,0))-widths/2
        heights=p['height_nm']*rng.uniform(.975,1.025,(3,3,4))[gy,gx,fi]
        z=heights*coverage(distance,edge)
    elif kind=='epitaxial_fin':
        centers=(np.arange(5)+.5)*width/5-width/2
        idx=np.argmin(abs(u[None,:,:]-centers[:,None,None]),axis=0);cx=centers[idx]
        cy=p['arch_center_y_nm']-height/2;radius=p['radius_nm']
        radial=np.abs(np.hypot(u-cx,v-cy)-radius)
        arc=np.where(v>=cy,radial,np.hypot(np.abs(u-cx)-radius,v-cy))
        arms=np.hypot(np.abs(u-cx)-radius,np.maximum(v-cy,0))
        distance=np.minimum(arc,arms)-p['width_nm']/2
        z=p['height_nm']*rng.uniform(.99,1.01,5)[idx]*coverage(distance,edge)
    elif kind=='photoresist_trench':
        phase=rng.uniform(0,2*np.pi,3)
        bend=sum(w*np.sin(2*np.pi*v/(height*scale)+phase[k]) for k,(w,scale) in enumerate(zip((.55,.3,.15),(.23,.081,.033))))*p['edge_roughness_nm']
        center=float(rng.uniform(-.06,.06)*width)
        z=-p['depth_nm']*coverage(np.abs(u-center-bend)-p['width_nm']/2,edge)
    else:
        pitch=p['pitch_nm'];phx,phy=rng.uniform(0,pitch,2)
        ix=np.floor((u+phx)/pitch+.5).astype(np.int32);iy=np.floor((v+phy)/pitch+.5).astype(np.int32)
        lx,ly=int(ix.min()),int(iy.min());jj=ix-lx;ii=iy-ly
        shape=(int(iy.max())-ly+1,int(ix.max())-lx+1)
        cx=ix*pitch-phx;cy=iy*pitch-phy
        r=np.hypot(u-cx,v-cy)
        radius=p['diameter_nm']/2*rng.uniform(.97,1.03,shape)[ii,jj]
        mask=coverage(r-radius,edge)
        depth=p['depth_nm']*rng.uniform(.95,1.05,shape)[ii,jj]
        if kind=='filled_contacts':z=-depth*mask
        else:
            bowl=np.clip(1-(r/radius)**2,0,1)**1.35
            z=-depth*bowl-p['edge_recess_nm']*mask-p['rolloff_nm']*np.exp(-.5*((r-radius)/(1.3*edge))**2)
    length=max(1.7*max(dx,dy),min(width,height)*.003)
    z=np.asarray(z,dtype=np.float32)
    z+=p['surface_rms_nm']*texture(z.shape,rng,dx,dy,length)
    offset=float(z[:,pad:pad+cols].mean());z-=offset
    p['global_height_offset_nm']=offset
    return z,z[:,pad:pad+cols].copy(),pad,dx,dy


def smooth_wander(rng,n):
    t=np.linspace(0,1,n);curve=np.zeros(n)
    for k in range(1,10):curve+=rng.normal()/k**1.6*np.sin(2*np.pi*k*t+rng.uniform(0,2*np.pi))
    curve-=curve.mean();return curve/max(np.max(np.abs(curve)),1e-10)


def drift_curve(kind,rng,n):
    t=np.linspace(0,1,n);alt=(-1.)**np.arange(n);w=smooth_wander(rng,n)
    amplitude=float(rng.uniform(*CFG['alternating_amplitude_nm']))
    if kind=='alternating':
        curve=amplitude*(alt+.08*w)
        info=dict(amplitude_group='empirical_alternating',target_max_abs_nm=amplitude,alternating_coefficient_nm=amplitude)
    else:
        bucket=str(rng.choice(['small','normal','strong'],p=[.2,.65,.15]))
        target=float(rng.uniform(*CFG['slow_drift_amplitude_nm'][bucket]['range']))
        sign=float(rng.choice([-1,1]));tau=None
        if kind=='linear':base=sign*(t-.5)+.025*w
        elif kind=='settling':
            tau=float(rng.uniform(*CFG['settling_tau_fraction_of_frame']))
            base=sign*(1-np.exp(-t/tau))+rng.uniform(-.55,.55)*t+.035*w
        elif kind=='wander':base=w+rng.uniform(-.12,.12)*(t-.5)
        else:raise ValueError(kind)
        base-=base.mean();base*=target/max(np.max(np.abs(base)),1e-10)
        amplitude=min(amplitude,target*.2)
        curve=base+amplitude*alt;curve-=curve.mean()
        factor=target/max(np.abs(curve));curve*=factor
        info=dict(amplitude_group=bucket,target_max_abs_nm=target,alternating_coefficient_nm=amplitude*factor,settling_tau_fraction=tau)
    curve-=curve.mean();return curve.astype(np.float32),info


def interp_rows(image, coords):
    coords=np.broadcast_to(coords,(image.shape[0],coords.shape[-1]))
    pos=np.clip(coords,0,image.shape[1]-1)
    left=np.floor(pos).astype(np.int32);right=np.minimum(left+1,image.shape[1]-1)
    weight=(pos-left).astype(np.float32)
    return np.take_along_axis(image,left,axis=1)*(1-weight)+np.take_along_axis(image,right,axis=1)*weight


def png_pair(raw,clean,raw_path,clean_path):
    lo=float(min(raw.min(),clean.min()));hi=float(max(raw.max(),clean.max()))
    scale=(hi-lo)/65535
    for arr,p in [(raw,raw_path),(clean,clean_path)]:
        encoded=np.rint(np.clip((arr-lo)/scale,0,65535)).astype(np.uint16)
        Image.fromarray(encoded).save(p,compress_level=1)
    return dict(offset_nm=lo,nm_per_code=scale,bits=16)


def initialize(config,destination):
    global CFG,DEST
    CFG=config;DEST=Path(destination)


def generate_parent(job):
    split,kind,index,angle=job
    parent_id=f'{split}_{kind}_{index:06d}'
    record_path=DEST/'parent_records'/split/kind/(parent_id+'.json')
    if record_path.exists():
        old=json.loads(record_path.read_text())
        if all((DEST/s['arrays']).exists() and (DEST/s['raw_png']).exists() and (DEST/s['ground_truth_png']).exists() for s in old['samples']):return old
    parent_seed=seed_for(CFG['seed'],split,kind,index,'surface')
    rng=np.random.default_rng(parent_seed)
    parameters=varied_parameters(kind,rng,angle)
    padded,clean,pad,x_pitch,y_pitch=render_parent(parameters,rng)
    rows,cols=clean.shape;x=np.arange(cols,dtype=np.float32)[None,:]
    clean_hash=hashlib.sha256(clean.tobytes()).hexdigest();samples=[]
    for drift_kind in CFG['drift_types']:
        sample_id=parent_id+'_'+drift_kind
        sample_seed=seed_for(parent_seed,drift_kind,'drift_noise')
        drng=np.random.default_rng(sample_seed)
        dx_nm,drift_parameters=drift_curve(drift_kind,drng,rows);dx=dx_nm/x_pitch
        geometry=interp_rows(padded,pad+x-dx[:,None]).astype(np.float32)
        sigma=float(drng.uniform(*CFG['measurement_noise_sigma_nm']))
        raw=geometry+drng.normal(0,sigma,geometry.shape).astype(np.float32)
        mask=((x+dx[:,None]>=1)&(x+dx[:,None]<=cols-2))
        oracle=interp_rows(geometry,x+dx[:,None])
        oracle_rmse=float(np.sqrt(np.mean((oracle[mask]-clean[mask])**2)))
        folder=DEST/split/kind/drift_kind
        paths={key:folder/sub/(sample_id+ext) for key,sub,ext in [('arrays','arrays','.npz'),('raw_png','raw','.png'),('ground_truth_png','ground_truth','.png')]}
        for path in paths.values():path.parent.mkdir(parents=True,exist_ok=True)
        save_npz(paths['arrays'],raw=raw,clean=clean,geometry_raw=geometry,dx=dx.astype(np.float32),dx_nm=dx_nm,dy=np.zeros(rows,dtype=np.float32),dz=np.zeros(rows,dtype=np.float32),valid_mask=mask,x_pitch_nm=np.float32(x_pitch),y_pitch_nm=np.float32(y_pitch),angle_deg=np.float32(angle))
        png_scale=png_pair(raw,clean,paths['raw_png'],paths['ground_truth_png'])
        entry=dict(sample_id=sample_id,parent_surface_id=parent_id,split=split,morphology=kind,drift_type=drift_kind,angle_deg=float(angle),parent_seed=parent_seed,sample_seed=sample_seed,shape=[rows,cols],x_pitch_nm=x_pitch,y_pitch_nm=y_pitch,source_type='synthetic',reference=CFG['references'][kind],surface_parameters=parameters,drift_parameters=drift_parameters,noise_sigma_nm=sigma,dx_max_abs_nm=float(np.max(np.abs(dx_nm))),dx_peak_to_peak_nm=float(np.ptp(dx_nm)),dx_max_abs_px=float(np.max(np.abs(dx))),dx_peak_to_peak_px=float(np.ptp(dx)),valid_fraction=float(mask.mean()),oracle_geometry_rmse_nm=oracle_rmse,ground_truth_array_sha256=clean_hash,png_height_scale=png_scale,arrays_sha256=sha_file(paths['arrays']),**{k:str(v.relative_to(DEST)) for k,v in paths.items()})
        samples.append(entry)
    record=dict(parent_surface_id=parent_id,split=split,morphology=kind,angle_deg=float(angle),parent_seed=parent_seed,surface_parameters=parameters,samples=samples)
    write_json(record_path,record)
    return record


def write_gt_csv(path,data_nm,header,pitch_nm):
    lines=[]
    for line in header:
        if line.startswith('# ImageWidthPixel,'):line=f'# ImageWidthPixel,{data_nm.shape[1]}'
        elif line.startswith('# ImageWidth,'):line=f'# ImageWidth,{data_nm.shape[1]*pitch_nm*1e-9:.15e}'
        lines.append(line.rstrip('\n\r'))
    lines.extend(['# GroundTruthMethod,classical mean-reference x registration + row mean subtraction','# HeightGauge,per-row mean zero'])
    with path.open('w') as f:
        f.write('\n'.join(lines)+'\n');np.savetxt(f,data_nm*1e-9,delimiter=',',fmt='%.12e')


def real_pairs(config,destination):
    dest=Path(destination);source=Path(config['real_source'])
    curves=np.load(config['real_curves'])
    previous=json.loads((HERE.parent/'data_analysis/real_drift_20261116/provenance.json').read_text())
    hashes={Path(r['file']).name:r['sha256'] for r in previous['sources']}
    folder=dest/'real_afm_68'
    for sub in ['raw','ground_truth','arrays','original_csv','ground_truth_csv']:(folder/sub).mkdir(parents=True,exist_ok=True)
    records=[]
    for p in sorted(source.glob('*.csv')):
        assert sha_file(p)==hashes[p.name]
        meta={};header=[]
        with p.open() as f:
            for line in f:
                if not line.startswith('#'):break
                header.append(line);k,_,v=line[1:].strip().partition(',');meta[k.strip()]=v.strip()
        raw_original=np.loadtxt(p,delimiter=',',comments='#')*1e9
        offset=float(raw_original.mean());raw=(raw_original-offset).astype(np.float32)
        dx=np.asarray(curves[p.stem+'__x_px'],dtype=np.float32)
        lo=int(round(float(-dx.min())));right=int(round(float(dx.max())))
        xx=np.arange(lo,raw.shape[1]-right,dtype=np.float32)[None,:]
        aligned=interp_rows(raw,xx+dx[:,None]);z_removed=aligned.mean(axis=1)
        clean=(aligned-z_removed[:,None]).astype(np.float32)
        mask=np.broadcast_to((xx+dx[:,None]>=0)&(xx+dx[:,None]<=raw.shape[1]-1),clean.shape)
        xp=float(meta['ImageWidth'])*1e9/raw.shape[1];yp=float(meta['ImageHeight'])*1e9/raw.shape[0]
        arrays=folder/'arrays'/(p.stem+'.npz');raw_png=folder/'raw'/(p.stem+'.png');gt_png=folder/'ground_truth'/(p.stem+'.png')
        save_npz(arrays,raw=raw,clean=clean,dx=dx,dx_nm=dx*xp,dy=np.zeros(len(dx),dtype=np.float32),dz=z_removed.astype(np.float32),valid_mask=mask,crop_left=np.int32(lo),crop_right=np.int32(right),x_pitch_nm=np.float32(xp),y_pitch_nm=np.float32(yp),original_global_height_offset_nm=np.float64(offset))
        scale=png_pair(raw,clean,raw_png,gt_png)
        shutil.copy2(p,folder/'original_csv'/p.name)
        write_gt_csv(folder/'ground_truth_csv'/p.name,clean,header,xp)
        records.append(dict(sample_id=p.stem,source_type='measured',ground_truth_type='classical_mean_reference',ground_truth_method=config['real_ground_truth_method'],rotation='native',original_height_offset_nm=offset,raw_shape=list(raw.shape),ground_truth_shape=list(clean.shape),crop_left=lo,crop_right=right,x_pitch_nm=xp,y_pitch_nm=yp,original_csv_sha256=sha_file(p),arrays_sha256=sha_file(arrays),raw_png=str(raw_png.relative_to(dest)),ground_truth_png=str(gt_png.relative_to(dest)),arrays=str(arrays.relative_to(dest)),original_csv=str((folder/'original_csv'/p.name).relative_to(dest)),ground_truth_csv=str((folder/'ground_truth_csv'/p.name).relative_to(dest)),png_height_scale=scale,dx_max_abs_nm=float(np.max(np.abs(dx))*xp),dx_peak_to_peak_nm=float(np.ptp(dx)*xp),z_removed_peak_to_peak_nm=float(np.ptp(z_removed)),valid_fraction=float(mask.mean())))
    with (folder/'manifest.jsonl').open('w') as f:
        for r in records:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    return records


def jobs_for(config,limit=None):
    jobs=[]
    for split,count in config['parents_per_morphology'].items():
        if limit:count=min(count,limit)
        for kind in config['morphologies']:
            rng=np.random.default_rng(seed_for(config['seed'],split,kind,'rotation'))
            strata=rng.permutation(count)
            angles=(strata+rng.random(count))/count*90
            jobs.extend((split,kind,i,float(angles[i])) for i in range(count))
    return jobs


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=HERE)
    parser.add_argument('--config',type=Path,default=HERE/'generation_config.json')
    parser.add_argument('--workers',type=int,default=8);parser.add_argument('--limit-parents',type=int)
    parser.add_argument('--skip-real',action='store_true');args=parser.parse_args()
    config=json.loads(args.config.read_text());dest=args.root.resolve();dest.mkdir(parents=True,exist_ok=True)
    config_hash=sha_file(args.config);lock=dest/'BUILD_CONFIG.json'
    build=dict(config_sha256=config_hash,generator_sha256=sha_file(__file__),limit_parents=args.limit_parents,config=config)
    if lock.exists():
        old=json.loads(lock.read_text())
        assert old['config_sha256']==config_hash and old['generator_sha256']==build['generator_sha256'] and old['limit_parents']==args.limit_parents,'Existing dataset uses another generator/config.'
    else:write_json(lock,build)
    jobs=jobs_for(config,args.limit_parents);started=time.perf_counter();parents=[]
    print(f'Starting {len(jobs)} independent parents / {len(jobs)*4} pairs with {args.workers} workers',flush=True)
    with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize,initargs=(config,str(dest))) as pool:
        futures={pool.submit(generate_parent,job):job for job in jobs}
        for future in as_completed(futures):
            parents.append(future.result())
            if len(parents)%100==0 or len(parents)==len(jobs):
                elapsed=time.perf_counter()-started;rate=len(parents)/max(elapsed,1e-6)
                progress=dict(parents_complete=len(parents),parents_total=len(jobs),pairs_complete=len(parents)*4,elapsed_seconds=elapsed,estimated_seconds_remaining=(len(jobs)-len(parents))/rate)
                write_json(dest/'progress.json',progress)
                print(json.dumps(progress),flush=True)
    samples=sorted([s for p in parents for s in p['samples']],key=lambda s:s['sample_id'])
    counts=Counter((s['split'],s['morphology'],s['drift_type']) for s in samples)
    for split in config['parents_per_morphology']:
        (dest/split).mkdir(exist_ok=True)
        with (dest/split/'manifest.jsonl').open('w') as f:
            for sample in samples:
                if sample['split']==split:f.write(json.dumps(sample,ensure_ascii=False)+'\n')
    with (dest/'class_balance.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['split','morphology','drift_type','pairs'])
        for k,v in sorted(counts.items()):w.writerow([*k,v])
    real=[] if args.skip_real else real_pairs(config,dest)
    summary=dict(dataset_id=config['dataset_id'],synthetic_pairs=len(samples),independent_parents=len(parents),real_pairs=len(real),pair_counts=dict(Counter(s['split'] for s in samples)),shape=config['shape'],rotation_range_degrees=[min(s['angle_deg'] for s in samples),max(s['angle_deg'] for s in samples)],combinations=24,seconds=time.perf_counter()-started,workers=args.workers,python=platform.python_version(),numpy=np.__version__,config_sha256=config_hash,generator_sha256=build['generator_sha256'],status='generated')
    write_json(dest/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
