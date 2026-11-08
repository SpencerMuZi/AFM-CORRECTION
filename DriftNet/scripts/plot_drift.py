"""Plot the measured per-row X-drift curves and their cycle structure."""
from __future__ import annotations

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

z = np.load(sys.argv[1])
names = list(z.files)
curves = [z[n] for n in names]
t = np.arange(180)

fig = plt.figure(figsize=(15, 9))
gs = fig.add_gridspec(3, 3, height_ratios=[1.3, 1, 1])

ax = fig.add_subplot(gs[0, :])
for c in curves:
    ax.plot(t, c, lw=0.7, alpha=0.55)
ax.set_title(f"per-row X drift, all {len(curves)} scans")
ax.set_xlabel("slow-scan row"); ax.set_ylabel("X shift (px = nm)")
ax.grid(alpha=0.3)

# the acquisition cycles through 5 parameter settings; group by position in it
ax = fig.add_subplot(gs[1, 0])
for k in range(5):
    grp = curves[k::5]
    ax.plot(t, np.mean([c for c in grp], axis=0), lw=2, label=f"phase {k} (n={len(grp)})")
ax.set_title("mean drift per cycle phase"); ax.legend(fontsize=7); ax.grid(alpha=0.3)
ax.set_xlabel("row"); ax.set_ylabel("X shift (px)")

ax = fig.add_subplot(gs[1, 1])
lin = np.array([np.polyfit(t, c, 1)[0] * 179 for c in curves])
ax.plot(lin, "o-", ms=3, lw=0.8)
ax.set_title("end-to-end shear per scan (chronological)")
ax.set_xlabel("scan index"); ax.set_ylabel("shear (px)"); ax.grid(alpha=0.3)

ax = fig.add_subplot(gs[1, 2])
res = np.array([c - np.polyval(np.polyfit(t, c, 1), t) for c in curves])
for r in res:
    ax.plot(t, r, lw=0.6, alpha=0.5)
ax.plot(t, res.mean(0), "k", lw=2, label="mean")
ax.set_title(f"non-linear part (shear removed), std {res.std():.2f} px")
ax.legend(fontsize=7); ax.grid(alpha=0.3); ax.set_xlabel("row")

ax = fig.add_subplot(gs[2, 0])
ax.hist(lin, bins=25); ax.set_title("shear distribution"); ax.set_xlabel("px")
ax = fig.add_subplot(gs[2, 1])
ax.hist(res.std(1), bins=25); ax.set_title("wiggle std distribution"); ax.set_xlabel("px")
ax = fig.add_subplot(gs[2, 2])
sp = np.abs(np.fft.rfft(res, axis=1)).mean(0)
ax.loglog(np.fft.rfftfreq(180)[1:], sp[1:])
ax.set_title("mean spectrum of the non-linear part")
ax.set_xlabel("cycles / row"); ax.grid(alpha=0.3, which="both")

fig.tight_layout()
fig.savefig(sys.argv[2], dpi=115)
print("wrote", sys.argv[2])
print(f"shear  range [{lin.min():.1f}, {lin.max():.1f}] px")
print(f"wiggle std per scan: mean {res.std(1).mean():.2f}, max {res.std(1).max():.2f} px")
