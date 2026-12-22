"""
Make the README figures from the measurement data.

    python make_figures.py --curves plots --setup-image captures/facecam_default_01_single.png

Inputs
    data/results.csv          written by `sfr.py measure ... --csv`
    data/imatest_results.csv  Imatest readouts, typed in from the Rescharts screen
    <curves>/<stem>_<direction>_mtf.csv   written by `sfr.py measure ... --plot-dir`
Outputs (in --out)
    setup.png, mtf_sharpness.png, imatest_vs_sfr.png
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

# Colours: fixed categorical order, one colour per camera setting in every figure.
SURFACE, TEXT, TEXT2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
SETTINGS = [  # (key in file name, label, colour)
    ("sharp_min", "Sharpness 0", "#257de0"),
    ("default", "Default sharpness", "#f47230"),
    ("sharp_max", "Max, ISO 275 (halos clipped)", "#00b894"),
    ("sharp_max_lowiso", "Max, low ISO", "#f2a600"),
]
COLOUR = {k: c for k, _, c in SETTINGS}
LABEL = {k: lab for k, lab, _ in SETTINGS}
METRIC_COLOUR = {"MTF50": "#257de0", "MTF50P": "#f47230"}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "legend.frameon": False,
})


def curve(curves_dir, setting, direction, capture="01"):
    stem = f"facecam_{setting}_{capture}_avg16"
    for name in (f"{stem}_{direction}_mtf.csv", f"{stem}_mtf.csv"):
        path = os.path.join(curves_dir, name)
        if os.path.exists(path):
            d = pd.read_csv(path)
            return d.iloc[:, 0].to_numpy(), d.iloc[:, 1].to_numpy()
    raise SystemExit(f"No curve file for {stem} ({direction}) in {curves_dir}")


def crossing(f, m, level, start=0):
    k = start + np.nonzero(m[start:] < level)[0][0] if level < m[start] else \
        start + np.nonzero(m[start:] >= level)[0][0]
    return f[k - 1] + (level - m[k - 1]) * (f[k] - f[k - 1]) / (m[k] - m[k - 1])


def fig_setup(image_path, out):
    import cv2
    img = cv2.imread(image_path)[..., ::-1]
    x0, y0, x1, y1 = 640, 210, 1240, 830
    fig, ax = plt.subplots(figsize=(5.2, 5.4))
    ax.imshow(img[y0:y1, x0:x1], extent=(x0, x1, y1, y0))
    rois = [((1009, 444, 100, 160), "Right edge\nhorizontal MTF", "right"),
            ((846, 360, 160, 100), "Top edge\nvertical MTF", "above")]
    for (x, y, w, h), text, where in rois:
        ax.add_patch(Rectangle((x, y), w, h, fill=False, ec="#257de0", lw=2))
        if where == "right":
            ax.text(x + w + 8, y + h / 2, text, color=TEXT, va="center", fontsize=9,
                    bbox=dict(fc="white", ec="none", alpha=0.85, pad=2))
        else:
            ax.text(x + w / 2, y - 10, text, color=TEXT, ha="center", va="bottom", fontsize=9,
                    bbox=dict(fc="white", ec="none", alpha=0.85, pad=2))
    ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)
    ax.grid(False)
    ax.set_xlabel("x (pixels)"); ax.set_ylabel("y (pixels)")
    ax.set_title("Target and the two ROIs (crop of a 1920x1080 frame)", color=TEXT, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_mtf(curves_dir, imatest, direction, out):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))

    # (a) sharpness 0 vs default
    for key in ("sharp_min", "default"):
        f, m = curve(curves_dir, key, direction)
        a.plot(f, m, color=COLOUR[key], lw=2, label=LABEL[key])
        f50 = crossing(f, m, 0.5)
        a.plot([f50], [0.5], "o", ms=8, color=COLOUR[key], mec="white", mew=2, zorder=5)
        if key == "default":
            a.annotate(f"MTF50 {f50:.3f}", (f50, 0.5), xytext=(8, 8),
                       textcoords="offset points", color=TEXT, fontsize=9)
        else:
            a.annotate(f"MTF50 {f50:.3f}", (f50, 0.5), xytext=(-10, -16), ha="right",
                       textcoords="offset points", color=TEXT, fontsize=9)
    a.axhline(0.5, color=TEXT2, lw=0.8, ls=":")
    a.axvline(0.5, color=TEXT2, lw=0.8, ls="--")
    a.text(0.505, 1.22, "Nyquist", color=TEXT2, fontsize=9)
    a.set_xlim(0, 1); a.set_ylim(0, 1.3)
    a.set_xlabel("Spatial frequency (cycles/pixel)"); a.set_ylabel("MTF")
    a.set_title("Sharpness 0 vs default", color=TEXT, loc="left", fontsize=11)
    a.legend(loc="upper right")

    # (b) maximum sharpness, and the two readings of MTF50P
    for key in ("sharp_max", "sharp_max_lowiso"):
        f, m = curve(curves_dir, key, direction)
        b.plot(f, m, color=COLOUR[key], lw=2, label=LABEL[key])
    f, m = curve(curves_dir, "sharp_max_lowiso", direction)
    search = f <= 0.5
    k_peak = int(np.argmax(m[search]))
    half = m[k_peak] / 2
    rising = crossing(f[:k_peak + 1], m[:k_peak + 1], half)
    falling = crossing(f, m, half, start=k_peak)
    b.plot([0, 1], [half, half], color=TEXT2, lw=0.8, ls=":")
    b.text(0.62, half + 0.08, f"half of peak = {half:.2f}", color=TEXT2, fontsize=9)
    b.axhline(1.0, color=TEXT2, lw=0.8, ls="-", alpha=0.5)
    b.axvline(0.5, color=TEXT2, lw=0.8, ls="--")
    row = imatest[(imatest.file == "facecam_sharp_max_lowiso_01_avg16.png") &
                  (imatest.direction == direction)]
    im_val = float(row.mtf50p_cp.iloc[0]) if len(row) else rising
    b.plot([rising], [half], "o", ms=8, color=TEXT, mec="white", mew=2, zorder=5)
    b.annotate(f"Imatest MTF50P {im_val:.3f}\n(crossing before the peak)", (rising, half),
               xytext=(0.01, 4.4), textcoords="data", color=TEXT, fontsize=9, va="center",
               arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8, shrinkB=5))
    b.plot([falling], [half], "o", ms=8, color=TEXT, mec="white", mew=2, zorder=5)
    b.annotate(f"sfr.py MTF50P {falling:.3f}\n(crossing after the peak)", (falling, half),
               xytext=(0.46, 2.65), textcoords="data", color=TEXT, fontsize=9, va="center",
               arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8, shrinkB=5))
    b.set_xlim(0, 1); b.set_ylim(0, 4.8)
    b.set_xlabel("Spatial frequency (cycles/pixel)"); b.set_ylabel("MTF")
    b.set_title("Maximum sharpness", color=TEXT, loc="left", fontsize=11)
    b.legend(loc="upper right")

    fig.suptitle(f"Elgato Facecam, {direction} MTF, capture 01 of each setting",
                 color=TEXT2, fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_compare(results, imatest, out):
    cases = [("sharp_min", "horizontal"), ("sharp_min", "vertical"),
             ("default", "horizontal"), ("default", "vertical")]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    ax.axvspan(-1, 1, color="#f1f1f1", zorder=0)
    ax.axvline(0, color=TEXT2, lw=1)
    labels = []
    for i, (key, direction) in enumerate(cases):
        file = f"facecam_{key}_01_avg16.png"
        mine = results[(results.file == file) & (results.direction == direction)].iloc[0]
        ref = imatest[(imatest.file == file) & (imatest.direction == direction)].iloc[0]
        y = len(cases) - 1 - i
        for j, (metric, col) in enumerate((("MTF50", "mtf50_cp"), ("MTF50P", "mtf50p_cp"))):
            diff = 100 * (mine[col] / ref[col] - 1)
            ax.plot([diff], [y + (0.12 if j == 0 else -0.12)], "o" if j == 0 else "D", ms=8,
                    color=METRIC_COLOUR[metric], mec="white", mew=1.5, zorder=3,
                    label=metric if i == 0 else None)
        labels.append((y, f"{LABEL[key]}, {direction}"))
    ax.set_yticks([y for y, _ in labels], [t for _, t in labels])
    ax.set_xlim(-3, 3)
    ax.set_ylim(-0.6, len(cases) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("sfr.py relative to Imatest (%)   shaded band = ±1 %")
    ax.set_title("Own implementation vs Imatest, same images and ROIs", color=TEXT,
                 loc="left", fontsize=11)
    ax.legend(loc="lower left", ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="data/results.csv")
    ap.add_argument("--imatest", default="data/imatest_results.csv")
    ap.add_argument("--curves", default="plots", help="folder with sfr.py --plot-dir output")
    ap.add_argument("--direction", default="vertical", choices=["horizontal", "vertical"])
    ap.add_argument("--setup-image", help="a capture to draw the ROIs on")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    results = pd.read_csv(args.results)
    imatest = pd.read_csv(args.imatest)
    if args.setup_image:
        fig_setup(args.setup_image, os.path.join(args.out, "setup.png"))
    fig_mtf(args.curves, imatest, args.direction, os.path.join(args.out, "mtf_sharpness.png"))
    fig_compare(results, imatest, os.path.join(args.out, "imatest_vs_sfr.png"))
    print(f"Figures written to {args.out}/")


if __name__ == "__main__":
    main()
