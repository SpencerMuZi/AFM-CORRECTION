"""NumPy-only clean surfaces and an independent, labelled scan simulator.

All shape coordinates are physical nm; dx is in fast-axis pixels. There is
no per-row height flattening. Phase 1 deliberately sets dy=dz=0.
"""
from __future__ import annotations

import hashlib
import numpy as np

TRAIN_FAMILIES = ("periodic_grating", "aperiodic_grating", "isolated_lines",
                  "hole_array", "steps_mesa", "fractal", "curved_lines", "particles")
HELDOUT_FAMILIES = ("rings", "polygon_mesa", "mixed")


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "little")


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))


def coordinates(cfg):
    rows, cols = cfg["rows"], cfg["cols"]
    x = (np.arange(cols) - (cols-1)/2) * cfg["x_pitch_nm"]
    y = (np.arange(rows) - (rows-1)/2) * cfg["y_pitch_nm"]
    return np.meshgrid(x, y)


def make_surface(family, cfg, seed):
    rng = np.random.default_rng(seed)
    x, y = coordinates(cfg)
    width, height = np.ptp(x), np.ptp(y)
    angle = rng.uniform(-18, 18) if rng.random() < 0.6 else rng.uniform(-80, 80)
    theta = np.deg2rad(angle)
    u, v = x*np.cos(theta) + y*np.sin(theta), -x*np.sin(theta) + y*np.cos(theta)
    depth, pitch, edge = rng.uniform(8, 65), rng.uniform(35, 100), rng.uniform(1.2, 4)
    if family == "periodic_grating":
        z = depth * sigmoid((np.cos(2*np.pi*(u+rng.uniform(0,pitch))/pitch)
                             - rng.uniform(-0.35,0.35)) * pitch/(2*np.pi*edge))
    elif family in ("aperiodic_grating", "isolated_lines"):
        z = np.zeros_like(x)
        if family == "aperiodic_grating":
            centers = np.arange(u.min()-pitch, u.max()+pitch, pitch)
            centers += rng.uniform(-0.25*pitch,0.25*pitch,len(centers))
        else:
            centers = rng.uniform(u.min()*0.65, u.max()*0.65, rng.integers(2,6))
        for c in centers:
            line_width = rng.uniform(8, pitch*0.6)
            z += rng.choice([-1,1])*depth*sigmoid((line_width/2-np.abs(u-c))/edge)
    elif family == "hole_array":
        px, py = rng.uniform(45,110), rng.uniform(55,140)
        a = ((u+rng.uniform(0,px)+px/2)%px-px/2)/(px*rng.uniform(0.22,0.38))
        b = ((v+rng.uniform(0,py)+py/2)%py-py/2)/(py*rng.uniform(0.22,0.38))
        z = rng.choice([-1,1])*depth*sigmoid((1-np.sqrt(a*a+b*b))/0.09)
    elif family == "steps_mesa":
        z = np.zeros_like(x)
        for boundary in np.sort(rng.uniform(u.min()*0.7,u.max()*0.7,rng.integers(2,5))):
            z += rng.uniform(-depth,depth)*sigmoid((u-boundary)/edge)
    elif family == "fractal":
        fy = np.fft.fftfreq(cfg["rows"], d=cfg["y_pitch_nm"])[:,None]
        fx = np.fft.rfftfreq(cfg["cols"], d=cfg["x_pitch_nm"])[None,:]
        freq = np.sqrt(fx**2 + (fy*rng.uniform(0.6,2.0))**2)
        freq[0,0] = np.inf
        spectrum = np.fft.rfft2(rng.normal(size=x.shape)) * freq**(-rng.uniform(1.2,2.8)/2)
        z = np.fft.irfft2(spectrum, s=x.shape)
        z = z/(z.std()+1e-8)*rng.uniform(4,20)
    elif family == "curved_lines":
        curvature = rng.uniform(4,22)*np.sin(2*np.pi*v/rng.uniform(180,500)+rng.uniform(0,6.28))
        curvature += rng.uniform(-8,8)*(v/max(height/2,1))**2
        z = depth*sigmoid((np.cos(2*np.pi*(u-curvature)/pitch)-rng.uniform(-.3,.3))*pitch/(2*np.pi*edge))
    elif family == "particles":
        z = np.zeros_like(x)
        for _ in range(rng.integers(18,45)):
            cx, cy = rng.uniform(-width/2,width/2), rng.uniform(-height/2,height/2)
            rx, ry = rng.uniform(8,30), rng.uniform(10,40)
            z += rng.uniform(0.2,1)*depth*np.exp(-0.5*((x-cx)**2/rx**2+(y-cy)**2/ry**2))
    elif family == "rings":
        z = np.zeros_like(x)
        for _ in range(rng.integers(5,10)):
            cx, cy = rng.uniform(-width/2,width/2), rng.uniform(-height/2,height/2)
            r = np.sqrt((x-cx)**2+(y-cy)**2)
            radius, thickness = rng.uniform(18,65), rng.uniform(4,12)
            z += depth*sigmoid((thickness/2-np.abs(r-radius))/edge)
    elif family == "polygon_mesa":
        z = np.zeros_like(x)
        for _ in range(rng.integers(6,12)):
            cx, cy = rng.uniform(-width/2,width/2), rng.uniform(-height/2,height/2)
            n, phase, radius = int(rng.integers(3,7)), rng.uniform(0,6.28), rng.uniform(20,65)
            distance = np.full_like(x, -np.inf)
            for a in phase+np.arange(n)*2*np.pi/n:
                distance = np.maximum(distance,(x-cx)*np.cos(a)+(y-cy)*np.sin(a))
            z += rng.uniform(-1,1)*depth*sigmoid((radius-distance)/edge)
    elif family == "mixed":
        a, _ = make_surface("particles",cfg,stable_seed(seed,"particles"))
        b, _ = make_surface("hole_array",cfg,stable_seed(seed,"holes"))
        boundary = sigmoid((x+0.15*y-rng.uniform(-50,50))/15)
        z = boundary*a+(1-boundary)*b
    else:
        raise ValueError(f"Unknown family: {family}")
    z -= np.median(z)  # single global height gauge; slow-axis topography stays intact
    return z.astype(np.float32), {"family":family,"seed":int(seed),"angle_deg":float(angle),
                                  "depth_parameter_nm":float(depth),"height_range_nm":float(np.ptp(z))}


def drift_curve(rows, rng, max_px=24, mode="id", zero=False):
    if zero:
        return np.zeros(rows,dtype=np.float32), "zero"
    t = np.linspace(0,1,rows)
    if mode == "ood":
        kind = str(rng.choice(["jump", "chirp", "piecewise"]))
        if kind == "jump":
            curve = 0.25*np.sin(2*np.pi*t)+np.where(t>rng.uniform(.25,.75),1.,0.)
        elif kind == "chirp":
            curve = np.sin(2*np.pi*(t+4*t*t)) + 0.5*t
        else:
            knots = np.linspace(0,1,7)
            curve = np.interp(t,knots,rng.normal(size=7))
    else:
        kind = "creep_shear_wander"
        f = np.fft.rfftfreq(rows)
        f[0] = 1/rows
        wander = np.fft.irfft(np.exp(1j*rng.uniform(0,2*np.pi,len(f))) / f**rng.uniform(.7,1.5),n=rows)
        wander /= wander.std()+1e-8
        curve = (rng.normal()*2*(t-.5) + rng.normal()*(1-np.exp(-t/rng.uniform(.03,.3)))
                 + rng.normal()*.6*wander + rng.normal()*.04*(-1.)**np.arange(rows))
    curve -= curve.mean()
    amplitude = rng.uniform(3,max_px)  # max |dx|; not peak-to-peak
    curve *= amplitude/(np.abs(curve).max()+1e-8)
    return curve.astype(np.float32),kind


def warp_numpy(image, shift):
    """Output[i,x] = image[i,x+shift[i]]; border values outside the source."""
    x = np.arange(image.shape[1])
    return np.stack([np.interp(x+s,x,row) for row,s in zip(image,shift)]).astype(np.float32)


def correction_mask(dx, cols, margin=1.0):
    """Valid target pixels with conservative exclusion of forward/inverse borders."""
    x = np.arange(cols)[None,:]
    return ((x>=margin)&(x<=cols-1-margin)&
            (x+dx[:,None]>=margin)&(x+dx[:,None]<=cols-1-margin))


def make_sample(clean, cfg, seed, mode="id", force_zero=False):
    rng = np.random.default_rng(seed)
    zero = force_zero or (mode=="id" and rng.random()<cfg["zero_probability_train"])
    dx,kind = drift_curve(len(clean),rng,cfg["drift_max_px"],mode,zero)
    geometry_raw = warp_numpy(clean,-dx)
    sigma = float(rng.uniform(*cfg["noise_sigma_nm"]))
    raw = geometry_raw + rng.normal(0,sigma,clean.shape).astype(np.float32)
    mask = correction_mask(dx,clean.shape[1])
    oracle = warp_numpy(geometry_raw,dx)
    # Oracle has interpolation error: correcting samples cannot undo lost bandwidth.
    info = {"seed":int(seed),"drift_kind":kind,"is_zero":bool(zero),
            "noise_sigma_nm":sigma,"dx_max_abs_px":float(np.abs(dx).max()),
            "dx_peak_to_peak_px":float(np.ptp(dx)),"valid_fraction":float(mask.mean()),
            "oracle_geometry_rmse_nm":float(np.sqrt(np.mean((oracle[mask]-clean[mask])**2)))}
    arrays = {"clean":clean,"raw":raw.astype(np.float32),"geometry_raw":geometry_raw,
              "dx":dx,"dy":np.zeros_like(dx),"dz":np.zeros_like(dx),"valid_mask":mask}
    return arrays,info
