"""Portable Pillow previews. CSV/NPZ retain quantitative float height data."""
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .synthesis import warp_numpy


def font(size=16):
    for path in ("/System/Library/Fonts/Supplemental/Arial.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(path,size)
        except OSError:
            pass
    return ImageFont.load_default()


def heatmap(z, lo, hi):
    anchors = np.array([[20,12,8],[92,40,13],[165,77,28],[221,144,75],[249,215,167],[255,249,237]])
    t = np.clip((z-lo)/max(hi-lo,1e-8),0,1)*(len(anchors)-1)
    a = np.minimum(t.astype(int),len(anchors)-2)
    rgb = anchors[a]*(1-(t-a)[...,None])+anchors[a+1]*(t-a)[...,None]
    return Image.fromarray(np.uint8(rgb))


def save_height(path,z,lo,hi):
    heatmap(z,lo,hi).save(path)


def curve_panel(dx, width, height=140):
    im = Image.new("RGB",(width,height),"white")
    d = ImageDraw.Draw(im)
    left,top,right,bottom = 58,30,width-14,height-30
    limit = max(2,float(np.abs(dx).max())*1.15)
    for value in [-limit,0,limit]:
        yy = bottom-(value+limit)/(2*limit)*(bottom-top)
        d.line([(left,yy),(right,yy)],fill="#dddddd")
        d.text((2,yy-8),f"{value:.1f}",font=font(12),fill="#555555")
    xs = np.linspace(left,right,len(dx))
    ys = bottom-(dx+limit)/(2*limit)*(bottom-top)
    d.line(list(zip(xs,ys)),fill="#2563a6",width=2)
    d.text((left,4),"Known dx (px); horizontal axis = scan row",font=font(14),fill="#222222")
    d.text((left,bottom+5),"0",font=font(12),fill="#555555")
    d.text((right-30,bottom+5),str(len(dx)-1),font=font(12),fill="#555555")
    return im


def comparison(path,arrays,title,predicted=None):
    clean,raw,dx = arrays["clean"],arrays["raw"],arrays["dx"]
    if predicted is None:
        third = warp_numpy(arrays["geometry_raw"],dx)
        third_title = "Oracle dx / noiseless source (NOT network output)"
    else:
        third = warp_numpy(raw,predicted)
        third_title = "Network X correction / height baseline preserved"
    lo,hi = float(min(clean.min(),raw.min())),float(max(clean.max(),raw.max()))
    w,h = clean.shape[1],clean.shape[0]
    gap,margin = 18,18
    width = 3*w+2*gap+2*margin
    canvas = Image.new("RGB",(width,h+245),"#f5f3ef")
    d = ImageDraw.Draw(canvas)
    d.text((margin,10),title,font=font(18),fill="#202020")
    titles = ["Clean GT (nm)","Observed: X drift + noise (nm)",third_title]
    for j,(z,label) in enumerate(zip((clean,raw,third),titles)):
        x = margin+j*(w+gap)
        d.text((x,42),label,font=font(12),fill="#333333")
        canvas.paste(heatmap(z,lo,hi),(x,66))
    # One shared color scale for all three panels.
    gradient = np.tile(np.linspace(lo,hi,width-2*margin),(10,1))
    canvas.paste(heatmap(gradient,lo,hi),(margin,h+78))
    d.text((margin,h+90),f"Shared scale: {lo:.2f} to {hi:.2f} nm | pixel aspect view; physical pitches in metadata",
           font=font(13),fill="#444444")
    canvas.paste(curve_panel(dx,width-2*margin,125),(margin,h+115))
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    canvas.save(path)


def overview(path,examples):
    tile_w,tile_h,columns = 640,226,3
    rows = (len(examples)+columns-1)//columns
    canvas = Image.new("RGB",(columns*tile_w,rows*tile_h+70),"#f5f3ef")
    d = ImageDraw.Draw(canvas)
    d.text((16,10),"Experiment 1 | procedural AFM surfaces and known X drift",font=font(24),fill="#222222")
    d.text((16,42),"Each pair: clean GT / observed. Shared height scale within each pair. No model has been trained.",font=font(16),fill="#555555")
    for i,(name,arrays) in enumerate(examples):
        x,y = (i%columns)*tile_w,(i//columns)*tile_h+70
        clean,raw = arrays["clean"],arrays["raw"]
        lo,hi = min(clean.min(),raw.min()),max(clean.max(),raw.max())
        d.text((x+12,y+5),name,font=font(18),fill="#222222")
        for j,z in enumerate((clean,raw)):
            im = heatmap(z,lo,hi).resize((302,142),Image.Resampling.BILINEAR)
            canvas.paste(im,(x+12+j*314,y+34))
        d.text((x+12,y+182),f"GT / observed | dx p-p {np.ptp(arrays['dx']):.1f} px | {lo:.1f}..{hi:.1f} nm",font=font(14),fill="#555555")
    canvas.save(path)


def build_preview_gallery(root,cfg):
    """Representative paths and paired previews at true physical aspect ratio."""
    root=Path(root)
    chosen={}
    for split in ("train","test_shape_ood"):
        for line in (root/"manifests"/f"{split}.jsonl").read_text().splitlines():
            record=json.loads(line)
            if record["family"] not in chosen and not record["is_zero"]:
                chosen[record["family"]]=record
    lines=["# 代表样本索引","", "每个 comparison.png 包含干净 GT、带偏差图、Oracle 参考和已知漂移曲线。Oracle 不是模型结果。", "",
           "physical_aspect 图片按 x/y 像素物理间距显示，用于观察实际形状；总览与 comparison 按数组像素比例显示。", "",
           "| 形貌 | 划分 | 像素比例对照 | 物理比例对照 | 带偏差 CSV | 干净 CSV |", "|---|---|---|---|---|---|"]
    for family,record in chosen.items():
        with np.load(root/record["npz"],allow_pickle=False) as arrays:
            clean,raw=arrays["clean"],arrays["raw"]
        thumb_width=280
        physical_height=(cfg["rows"]-1)*cfg["y_pitch_nm"]
        physical_width=(cfg["cols"]-1)*cfg["x_pitch_nm"]
        thumb_height=max(1,round(thumb_width*physical_height/physical_width))
        canvas=Image.new("RGB",(2*thumb_width+48,thumb_height+96),"#f5f3ef")
        d=ImageDraw.Draw(canvas)
        d.text((16,8),f"{family} | true physical aspect",font=font(18),fill="#222222")
        d.text((16,34),f"{physical_width:.0f} x {physical_height:.0f} nm | clean GT / observed",font=font(14),fill="#555555")
        lo,hi=min(clean.min(),raw.min()),max(clean.max(),raw.max())
        for i,z in enumerate((clean,raw)):
            canvas.paste(heatmap(z,lo,hi).resize((thumb_width,thumb_height),Image.Resampling.BILINEAR),(16+i*(thumb_width+16),60))
        d.text((16,thumb_height+68),f"Shared height scale: {lo:.2f} to {hi:.2f} nm",font=font(14),fill="#555555")
        filename=f"{family}_physical_aspect.png"
        canvas.save(root/"previews"/filename)
        sample=record["sample_dir"]
        lines.append(f"| {family} | {record['split']} | [查看](../{sample}/comparison.png) | [查看]({filename}) | [CSV](../{sample}/raw.csv) | [CSV](../{record['clean_csv']}) |")
    (root/"previews/代表样本索引.md").write_text("\n".join(lines)+"\n")
