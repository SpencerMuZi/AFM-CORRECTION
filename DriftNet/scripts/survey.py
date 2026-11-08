"""Survey every csv in a directory: header fields + basic array stats."""
import sys, glob, os
import numpy as np
from nfi_io import read_csv, scan_meta

paths = sorted(glob.glob(os.path.join(sys.argv[1], "*.csv")))
hdr = ["file", "date", "time", "rows", "cols", "w_um", "h_um", "fast", "recon",
       "nan%", "min_nm", "max_nm", "mean_um", "std_nm", "rowmean_range_nm"]
print("\t".join(hdr))
for p in paths:
    a, m = read_csv(p)
    s = scan_meta(m)
    fin = np.isfinite(a)
    v = a[fin]
    rowmean = np.nanmean(np.where(fin, a, np.nan), axis=1)
    print("\t".join(str(x) for x in [
        os.path.basename(p), s["date"], s["time"], a.shape[0], a.shape[1],
        round(s["width_m"] * 1e6, 4), round(s["height_m"] * 1e6, 4),
        s["fast_axis"], s["reconstruction"],
        round(100 * (1 - fin.mean()), 3),
        round(v.min() * 1e9, 2), round(v.max() * 1e9, 2),
        round(v.mean() * 1e6, 4), round(v.std() * 1e9, 3),
        round(np.ptp(rowmean) * 1e9, 3),
    ]))
