"""
Slanted-edge MTF (ISO 12233 style), finished version.

Same structure as sfr_skeleton.py, with the four algorithm steps filled in and
the two sfrmat refinements (derivative and slant correction) included.

    pip install numpy scipy pillow matplotlib opencv-python

    python sfr.py selftest
    python sfr.py synthetic synthetic_edge.png --sigma 0.8
    python sfr.py measure facecam_default_01_avg16.png --roi 1009 444 100 160 --plot-dir plots
    python sfr.py measure facecam_*_avg16.png --roi 1009 444 100 160 --csv results.csv --plot-dir plots

--roi is left, top, width, height in pixels, the same numbers you use in Imatest.
Use the same ROI and the same gamma (default 0.5) in both tools when you compare.

Outputs per image: edge angle, MTF50 (cycles/pixel and LW/PH), MTF50P, peak MTF,
MTF at Nyquist and 10-90 % rise distance. --plot-dir also writes the full MTF
curve as CSV so you can overlay it with Imatest's curve.
"""
import argparse
import csv
import os
import sys

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

NBIN = 4  # 4x oversampling, as in ISO 12233 / sfrmat


# ----------------------------------------------------------------------------
# Plumbing
# ----------------------------------------------------------------------------
def read_image(path):
    """Read an 8- or 16-bit image as float in 0..1, RGB order (or 2-D for grey)."""
    import cv2  # OpenCV keeps 16-bit colour PNGs at 16 bits; Pillow drops them to 8
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise SystemExit(f"Could not read {path}")
    maxval = 65535.0 if img.dtype == np.uint16 else 255.0
    img = img.astype(np.float64) / maxval
    if img.ndim == 3:
        img = img[..., 2::-1]  # BGR(A) -> RGB
    return img


def load_roi(img, x, y, w, h, gamma=0.5):
    """Crop the ROI, convert to luminance and linearise.

    Imatest's default 'input gamma' is 0.5, meaning pixel = linear ** 0.5,
    so linear = pixel ** (1 / 0.5). Use the same gamma in both tools.
    """
    if img.ndim == 3:
        img = img @ np.array([0.30, 0.59, 0.11])  # Imatest's default Y weights
    if y < 0 or x < 0 or y + h > img.shape[0] or x + w > img.shape[1]:
        raise SystemExit(f"ROI {x} {y} {w} {h} is outside the {img.shape[1]}x{img.shape[0]} image")
    return img[y:y + h, x:x + w] ** (1.0 / gamma)


def orient(roi):
    """Rotate/flip so the edge is near-vertical with the dark side on the left.

    Returns (roi, transposed). transposed=True means the edge was near-horizontal,
    so the result is the vertical MTF.
    """
    gx = np.abs(np.diff(roi, axis=1)).mean()
    gy = np.abs(np.diff(roi, axis=0)).mean()
    transposed = gy > gx
    if transposed:
        roi = roi.T
    if roi[:, :3].mean() > roi[:, -3:].mean():
        roi = roi[:, ::-1]
    return roi, transposed


def hamming(n, centre):
    """Hamming window of length n centred at a (possibly fractional) index.

    Same idea as sfrmat's ahamming: stretched so it reaches the nearer end of
    the array smoothly even when the centre is off-centre.
    """
    half = max(centre, n - 1 - centre)
    arg = np.arange(n) - centre
    return 0.54 + 0.46 * np.cos(np.pi * arg / half)


def centroid(v):
    """Centre of mass of a 1-D array (in index units)."""
    return np.sum(np.arange(len(v)) * v) / np.sum(v)


def crossing(freq, mtf, level, start=0):
    """First frequency at or after index `start` where mtf falls below `level`."""
    below = np.nonzero(mtf[start:] < level)[0]
    if len(below) == 0:
        return float("nan")
    k = start + below[0]
    if k == 0:
        return float("nan")
    return freq[k - 1] + (level - mtf[k - 1]) * (freq[k] - freq[k - 1]) / (mtf[k] - mtf[k - 1])


def mtf50(freq, mtf):
    """First frequency where the MTF falls to 0.5."""
    return crossing(freq, mtf, 0.5)


def mtf50p(freq, mtf, fmax=0.5):
    """Frequency where the MTF falls to half of its peak (Imatest's MTF50P).

    Useful for sharpened images, where the peak is above 1 and MTF50 rewards
    the overshoot.
    """
    search = freq <= fmax
    k_peak = int(np.argmax(mtf[search]))
    return crossing(freq, mtf, 0.5 * mtf[k_peak], start=k_peak)


def rise_10_90(esf, nbin=NBIN):
    """10-90 % rise distance of the edge, in pixels."""
    n = len(esf)
    lo = esf[: n // 10].mean()
    hi = esf[-n // 10:].mean()
    e = (esf - lo) / (hi - lo)
    x = (np.arange(n) - n // 2) / nbin

    def first_cross(level):
        k = np.nonzero(e >= level)[0][0]
        return x[k - 1] + (level - e[k - 1]) * (x[k] - x[k - 1]) / (e[k] - e[k - 1])
    return first_cross(0.9) - first_cross(0.1)


# ----------------------------------------------------------------------------
# The algorithm
# ----------------------------------------------------------------------------
def find_edge(roi, passes=3):
    """STEP 1. Find the edge: fit x = slope * row + offset (pixels).

    For each row, the derivative along the row peaks at the edge. Its centroid,
    taken under a Hamming window, is the edge position in that row with
    sub-pixel precision. A straight line through those positions is the edge.
    The window is first centred on the middle of the row, then on the fitted
    line, which removes the bias a badly placed window causes.
    """
    nrows, ncols = roi.shape
    d = np.zeros_like(roi)
    d[:, 1:] = roi[:, 1:] - roi[:, :-1]  # sample k sits halfway between pixels k-1 and k
    rows = np.arange(nrows)

    centres = np.full(nrows, ncols / 2)
    fit = None
    for _ in range(passes):
        pos = np.array([centroid(d[r] * hamming(ncols, centres[r])) for r in rows]) - 0.5
        fit = np.polyfit(rows, pos, 1)
        centres = np.polyval(fit, rows)

    slope, offset = fit
    if abs(np.degrees(np.arctan(slope))) < 1.0:
        raise SystemExit("Edge is almost exactly vertical/horizontal. Tilt the target 2-10 degrees.")
    return slope, offset


def edge_profile(roi, slope, offset, nbin=NBIN):
    """STEP 2. Build the 4x oversampled edge spread function (ESF).

    Because the edge is tilted, every row crosses it at a different sub-pixel
    phase. Projecting every pixel onto its horizontal distance from the fitted
    edge and averaging in 1/4-pixel bins gives an edge profile sampled 4x finer
    than the pixel grid.
    """
    nrows, ncols = roi.shape

    # Use a whole number of phase cycles so every sub-pixel phase is sampled
    # equally often (sfrmat does the same).
    cycles = np.floor(nrows * abs(slope))
    if cycles < 1:
        raise SystemExit("ROI is too short for this edge angle. Make it taller along the edge.")
    n = int(round(cycles / abs(slope)))
    roi = roi[:n]

    length = ncols * nbin
    r, c = np.mgrid[0:n, 0:ncols]
    dist = c - (slope * r + offset)
    idx = np.floor(dist * nbin).astype(int) + length // 2
    ok = (idx >= 0) & (idx < length)

    sums = np.bincount(idx[ok], weights=roi[ok], minlength=length)
    counts = np.bincount(idx[ok], minlength=length)
    filled = counts > 0
    k = np.arange(length)
    return np.interp(k, k[filled], sums[filled] / counts[filled])


def line_spread(esf):
    """STEP 3. Differentiate the ESF to get the line spread function (LSF)."""
    lsf = np.zeros_like(esf)
    lsf[1:-1] = (esf[2:] - esf[:-2]) / 2  # central difference
    lsf[0], lsf[-1] = lsf[1], lsf[-2]
    return lsf


def mtf_curve(lsf, nbin=NBIN, slope=0.0):
    """STEP 4. Fourier transform the LSF to get the MTF.

    Returns (freq, mtf) for 0 ... nbin/2 cycles/pixel.
    """
    windowed = lsf * hamming(len(lsf), centroid(np.abs(lsf)))  # tame noise in the tails
    spectrum = np.abs(np.fft.fft(windowed))
    mtf = spectrum / spectrum[0]
    freq = np.arange(len(lsf)) * nbin / len(lsf)  # samples are 1/nbin px apart
    half = len(lsf) // 2
    freq, mtf = freq[:half], mtf[:half]

    # Refinement a: the central difference is not a perfect derivative; its
    # frequency response is sinc(2 f / nbin). Undo it (sfrmat's fir2fix).
    mtf = mtf / np.maximum(np.sinc(2 * freq / nbin), 0.1)

    # Refinement b: bins are horizontal distances, but the blur is measured
    # across the edge, which is cos(angle) shorter.
    freq = freq / np.cos(np.arctan(slope))
    return freq, mtf


# ----------------------------------------------------------------------------
# Chain, synthetic data, self-test, CLI
# ----------------------------------------------------------------------------
def measure(roi):
    roi, transposed = orient(roi)
    slope, offset = find_edge(roi)
    esf = edge_profile(roi, slope, offset)
    lsf = line_spread(esf)
    freq, mtf = mtf_curve(lsf, slope=slope)
    return dict(freq=freq, mtf=mtf, esf=esf, lsf=lsf, slope=slope, offset=offset,
                transposed=transposed, angle=float(np.degrees(np.arctan(slope))),
                mtf50=mtf50(freq, mtf), mtf50p=mtf50p(freq, mtf),
                peak=float(mtf[freq <= 0.5].max()),
                nyquist=float(np.interp(0.5, freq, mtf)),
                rise=rise_10_90(esf))


def synthetic_square(sigma=0.8, angle_deg=5.0, side=260, lo=0.05, hi=0.80, gamma=0.5,
                     noise_dn=0.0, h=1080, w=1920, ss=8, seed=0):
    """A 1920x1080 frame of a dark square tilted by angle_deg, blurred by a Gaussian
    of sigma pixels, integrated over square pixels, gamma-encoded like a camera.
    Its MTF is known exactly, see expected_mtf50()."""
    th = np.deg2rad(angle_deg)
    cy, cx, half = h / 2, w / 2, side / 2
    pad = int(half * 1.5 + 6 * sigma + 4)
    y0, x0 = int(cy - pad), int(cx - pad)
    n = 2 * pad
    off = (np.arange(ss) + 0.5) / ss - 0.5
    yy = (np.arange(y0, y0 + n)[:, None] + off).reshape(-1)[:, None] - cy
    xx = (np.arange(x0, x0 + n)[:, None] + off).reshape(-1)[None, :] - cx
    u = xx * np.cos(th) + yy * np.sin(th)
    v = -xx * np.sin(th) + yy * np.cos(th)
    inside = ((norm.cdf((half - u) / sigma) - norm.cdf((-half - u) / sigma)) *
              (norm.cdf((half - v) / sigma) - norm.cdf((-half - v) / sigma)))
    lin = (hi - (hi - lo) * inside).reshape(n, ss, n, ss).mean(axis=(1, 3))
    frame = np.full((h, w), hi)
    frame[y0:y0 + n, x0:x0 + n] = lin
    enc = 255 * frame ** gamma
    if noise_dn:
        enc += np.random.default_rng(seed).normal(0, noise_dn, enc.shape)
    return np.clip(np.round(enc), 0, 255).astype(np.uint8)


def synthetic_right_edge_roi(side=260, angle_deg=5.0, h=1080, w=1920, rw=100, rh=160):
    th = np.deg2rad(angle_deg)
    cx = w / 2 + side / 2 * np.cos(th)
    cy = h / 2 + side / 2 * np.sin(th)
    return int(cx - rw / 2), int(cy - rh / 2), rw, rh


def expected_mtf50(sigma, angle_deg=5.0):
    """Exact MTF50 across the edge: Gaussian blur x square pixel aperture."""
    th = np.deg2rad(angle_deg)

    def f(v):
        return (np.exp(-2 * np.pi ** 2 * sigma ** 2 * v ** 2)
                * np.sinc(v * np.cos(th)) * np.sinc(v * np.sin(th)) - 0.5)
    return brentq(f, 1e-4, 2.0)


def selftest():
    print("Self-test on synthetic edges with a known MTF50\n")
    worst = 0.0
    for sigma in (0.5, 0.8, 1.2, 2.0):
        img = synthetic_square(sigma=sigma, noise_dn=0.5)
        x, y, w, h = synthetic_right_edge_roi()
        roi = (img[y:y + h, x:x + w].astype(float) / 255) ** 2
        r = measure(roi)
        exp_ = expected_mtf50(sigma)
        err = 100 * (r["mtf50"] / exp_ - 1)
        worst = max(worst, abs(err))
        print(f"  blur sigma {sigma:.1f} px: measured {r['mtf50']:.4f} c/p, exact {exp_:.4f} c/p, "
              f"error {err:+.2f} %, edge angle {r['angle']:+.2f} deg")
    print()
    print("PASS" if worst < 1.0 else "CHECK", f"(worst error {worst:.2f} %)")


def plot(r, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    x = (np.arange(len(r["esf"])) - len(r["esf"]) // 2) / NBIN
    ax[0].plot(x, r["esf"]); ax[0].set_title(f"Edge spread   10-90 % rise {r['rise']:.2f} px")
    ax[1].plot(x, r["lsf"]); ax[1].set_title("Line spread")
    for a in ax[:2]:
        a.set_xlim(-8, 8); a.set_xlabel("pixels")
    keep = r["freq"] <= 1.0
    ax[2].plot(r["freq"][keep], r["mtf"][keep])
    ax[2].axhline(0.5, color="0.6", lw=0.8)
    ax[2].axvline(0.5, color="0.6", lw=0.8, ls=":")
    ax[2].axvline(r["mtf50"], color="C3", lw=1, label=f"MTF50 {r['mtf50']:.3f}")
    if abs(r["mtf50p"] - r["mtf50"]) > 1e-3:
        ax[2].axvline(r["mtf50p"], color="C1", lw=1, ls="--", label=f"MTF50P {r['mtf50p']:.3f}")
    ax[2].legend(frameon=False)
    ax[2].set_title("MTF")
    ax[2].set_xlabel("cycles/pixel (dotted = Nyquist)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    s = sub.add_parser("synthetic", help="write a test frame with known MTF50 (also try it in Imatest)")
    s.add_argument("out")
    s.add_argument("--sigma", type=float, default=0.8)
    s.add_argument("--noise", type=float, default=0.5, help="noise in 8-bit DN")
    m = sub.add_parser("measure")
    m.add_argument("images", nargs="+")
    m.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"), required=True)
    m.add_argument("--gamma", type=float, default=0.5)
    m.add_argument("--csv", help="append one summary row per image to this CSV")
    m.add_argument("--plot-dir", help="save <image>_mtf.png and <image>_mtf.csv here")
    args = ap.parse_args()

    if args.cmd == "selftest":
        selftest()
        return
    if args.cmd == "synthetic":
        import cv2
        cv2.imwrite(args.out, synthetic_square(sigma=args.sigma, noise_dn=args.noise))
        x, y, w, h = synthetic_right_edge_roi()
        print(f"Wrote {args.out}")
        print(f"Right-edge ROI: X={x} Y={y} W={w} H={h}")
        print(f"Exact MTF50 = {expected_mtf50(args.sigma):.4f} cycles/pixel "
              f"= {2 * 1080 * expected_mtf50(args.sigma):.0f} LW/PH (gamma 0.5)")
        return

    if args.plot_dir:
        os.makedirs(args.plot_dir, exist_ok=True)
    rows = []
    for path in args.images:
        img = read_image(path)
        img_h = img.shape[0]
        r = measure(load_roi(img, *args.roi, gamma=args.gamma))
        direction = "vertical" if r["transposed"] else "horizontal"
        row = {
            "file": os.path.basename(path), "roi": " ".join(map(str, args.roi)), "gamma": args.gamma,
            "direction": direction, "edge_angle_deg": round(r["angle"], 3),
            "mtf50_cp": round(r["mtf50"], 4), "mtf50_lwph": round(2 * img_h * r["mtf50"], 1),
            "mtf50p_cp": round(r["mtf50p"], 4), "mtf50p_lwph": round(2 * img_h * r["mtf50p"], 1),
            "peak_mtf": round(r["peak"], 3), "mtf_nyquist": round(r["nyquist"], 3),
            "rise_10_90_px": round(r["rise"], 3),
        }
        rows.append(row)
        print(f"{row['file']}: {direction} MTF, edge {row['edge_angle_deg']:+.2f} deg | "
              f"MTF50 {row['mtf50_cp']:.4f} c/p = {row['mtf50_lwph']:.0f} LW/PH | "
              f"MTF50P {row['mtf50p_cp']:.4f} c/p | peak {row['peak_mtf']:.2f} | "
              f"Nyquist {row['mtf_nyquist']:.3f} | rise {row['rise_10_90_px']:.2f} px")
        if r["mtf50"] > 0.5 or r["peak"] > 1.5:
            print("   note: MTF50 is not meaningful here (strong sharpening, curve stays near 0.5 "
                  "past Nyquist). Compare MTF50P instead.")
        if args.plot_dir:
            stem = os.path.join(args.plot_dir,
                                f"{os.path.splitext(os.path.basename(path))[0]}_{direction}")
            plot(r, f"{stem}_mtf.png", f"{row['file']}  ROI {row['roi']}")
            with open(f"{stem}_mtf.csv", "w", newline="") as fh:
                wr = csv.writer(fh)
                wr.writerow(["freq_cycles_per_pixel", "mtf"])
                keep = r["freq"] <= 1.0
                wr.writerows(zip(np.round(r["freq"][keep], 5), np.round(r["mtf"][keep], 5)))

    if args.csv:
        new = not os.path.exists(args.csv)
        with open(args.csv, "a", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            if new:
                wr.writeheader()
            wr.writerows(rows)
        print(f"Summary appended to {args.csv}")


if __name__ == "__main__":
    sys.exit(main())
