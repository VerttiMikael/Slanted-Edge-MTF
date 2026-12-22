# Slanted-edge MTF: manual ISO 12233 implementation vs Imatest

I measured the sharpness of an Elgato Facecam webcam with the slanted-edge method of ISO 12233,
implemented the measurement in Python and compared it with Imatest Master on the same images and
regions of interest. Varying the camera's sharpness setting separates the contribution of the
lens from that of the image processing.

Where MTF50 and MTF50P are well defined (sharpness 0 and default), my implementation agrees with
Imatest within 0.3 % and 1.3 % respectively, and repeated captures agree within 0.5 % on MTF50. The default setting raises MTF50 by 39 % over
sharpness 0, and at maximum sharpness neither MTF50 nor MTF50P describes the camera.

![sfr.py vs Imatest](figures/imatest_vs_sfr.png)

## Setup

![Target and ROIs](figures/setup.png)

| | |
|---|---|
| Camera | Elgato Facecam, 1920×1080, settings saved to the camera from Elgato's software |
| Exposure | Manual, ISO 275, 1/50 s (a multiple of the 50 Hz mains period, so LED lights don't flicker) |
| White balance | Fixed at 2800 K (warm indoor light, about 2700 K) |
| Processing | Noise reduction off, sharpness 0 / default / 100 |
| Target | Black square printed on white paper, tilted 5°, about 114 mm wide, taped to a wall |
| Geometry | Camera on a fixed mount, 50 cm from the wall, target in the centre of the frame |
| Capture | 16 consecutive frames averaged into one 16-bit PNG (`capture_facecam.py`) |
| ROIs | Right edge: 100×160 px at x = 1009, y = 444 (horizontal MTF). Top edge: 160×100 px at x = 846, y = 360 (vertical MTF). Imatest counts pixels from 1, so its boxes are L = 1010, R = 1109, T = 445, B = 604 and L = 847, R = 1006, T = 361, B = 460 |

The capture script rejects frames in which the paper clips in any colour channel or the image shifts
by more than 0.1 px during the capture, measured with ECC image registration so that sensor noise does
not trigger the check. At maximum sharpness the halos beside the edge clipped at ISO 275, so I repeated
that setting at ISO 100, labelled "low ISO" below.

## Method

`sfr.py` follows the four steps of ISO 12233:

1. The Hamming-windowed centroid of each row's derivative locates the edge to sub-pixel precision.
   A line is fitted through these positions and refitted with the windows centred on it.
2. Each row crosses the tilted edge at a different sub-pixel phase, so averaging all pixels in
   ¼-pixel bins of distance from the line gives a 4× oversampled edge spread function. A whole number
   of phase cycles of rows is used so that every phase is sampled equally.
3. Its derivative is the line spread function.
4. The normalised magnitude of the Fourier transform of the windowed line spread function is the MTF.

Following Peter Burns' sfrmat, the result is corrected for the frequency response of the
finite-difference derivative and for the edge angle. Pixel values are converted to luminance
(Y = 0.30 R + 0.59 G + 0.11 B) and linearised with an encoding gamma of 0.5, matching Imatest's
defaults. On synthetic edges with a known Gaussian blur (σ = 0.5 to 2 px), where MTF50 can be calculated
exactly, `python sfr.py selftest` gives a largest error of 0.6 %. Without the two corrections the
sharpest edge reads up to about 4 % low.

## Results

![Imatest result, default sharpness, right edge](figures/imatest_default_right_edge.png)

*Imatest Rescharts result for default sharpness, right edge (capture 01). Black is luminance, red and
blue are the colour channels.*

Table 1 compares both tools on capture 01 of each setting with identical ROIs. Values are in
cycles/pixel. The 10–90 % rise distances agree within 2 % and the edge angles within 0.1°.

**Table 1.** sfr.py vs Imatest

| Setting | Edge | MTF50 Imatest | MTF50 sfr.py | Diff | MTF50P Imatest | MTF50P sfr.py | Diff |
|---|---|---|---|---|---|---|---|
| Sharpness 0 | horizontal | 0.2182 | 0.2189 | +0.3 % | 0.2182 | 0.2189 | +0.3 % |
| Sharpness 0 | vertical | 0.2073 | 0.2074 | 0.0 % | 0.2073 | 0.2074 | 0.0 % |
| Default | horizontal | 0.3026 | 0.3034 | +0.3 % | 0.2835 | 0.2861 | +0.9 % |
| Default | vertical | 0.3013 | 0.3004 | −0.3 % | 0.2809 | 0.2844 | +1.2 % |
| Max, ISO 275 | horizontal | 0.518 | 0.483 | n/a | 0.2834 | 0.2855 | +0.7 % |
| Max, ISO 275 | vertical | NaN | 1.19 | n/a | 0.4113 | 0.3126 | −24 % |
| Max, low ISO | horizontal | NaN | 0.90 | n/a | 0.0500 | 0.3600 | n/a |
| Max, low ISO | vertical | NaN | 0.91 | n/a | 0.0504 | 0.3611 | n/a |

**Table 2.** Sharpness sweep, sfr.py, mean of three captures (horizontal / vertical)

| Setting | MTF50 (c/p) | MTF50 (LW/PH) | MTF50P (c/p) | Peak MTF | 10–90 % rise (px) |
|---|---|---|---|---|---|
| Sharpness 0 | 0.219 / 0.207 | 473 / 447 | 0.219 / 0.207 | 1.00 / 1.00 | 2.29 / 2.46 |
| Default | 0.304 / 0.301 | 656 / 649 | 0.286 / 0.285 | 1.19 / 1.16 | 1.32 / 1.42 |
| Max, ISO 275 (halos clipped) | n/a | n/a | 0.286 / 0.312 | 1.65 / 1.60 | 0.86 / 1.02 |
| Max, low ISO | n/a | n/a | 0.361 / 0.364 | 3.92 / 3.77 | 0.68 / 0.86 |

![MTF curves](figures/mtf_sharpness.png)

## Discussion

Where the metrics are well defined, the remaining differences of up to 1.3 % are consistent with the
tools' different noise handling: Imatest's default MTF noise reduction (modified apodization) against
the Hamming window in `sfr.py`.

Much of the default sharpness comes from processing. The default setting raises MTF50 by 39 %
horizontally and 45 % vertically over sharpness 0, where the MTF never exceeds 1. Sharpness 0 is
therefore the closest to the lens and sensor response, about 0.22 cycles/pixel or 470 LW/PH.

Heavy sharpening makes both single-number metrics unreliable. At maximum sharpness the MTF stays near
or above 0.5 well past Nyquist, so MTF50 is undefined in Imatest and falls on ringing in `sfr.py`,
where three identical captures give 0.90, 1.28 and 1.28. MTF50P, the frequency at which the MTF falls
to half its peak, becomes ambiguous once the peak exceeds 2. With a peak of about 3.8 the half-peak
level of 1.9 is crossed both on the way up (0.050, Imatest) and on the way down (0.361, `sfr.py`).
Where the curve runs almost flat at that level (ISO 275, vertical), the two tools differ by 24 %. The
MTF at a fixed frequency is more informative for such images. At 0.25 c/p (vertical, capture 01) it
ranks the settings in the expected order: 0.37 at sharpness 0, 0.76 at default, 1.13 at maximum with
clipped halos and 3.41 at maximum with low ISO.

Clipping also hides sharpening. With clipped halos at ISO 275 the peak MTF was 1.6 and the horizontal
MTF50P matched the default setting (0.286). Without clipping the peak is about 3.9. Part of this
difference may come from ISO-dependent processing, which capturing default sharpness at both ISO values
would separate.

At sharpness 0 the vertical MTF50 is about 5 % below the horizontal (0.207 vs 0.219) in all three
captures, possibly from lens astigmatism or from rows and columns being processed differently. The gap
shrinks to 1 % at default sharpness. In Imatest's per-channel curves the blue channel also appears
sharper than red and luminance. My hypothesis is that the camera sharpens brightness and adds the same
absolute halo to every colour channel, which is relatively larger in the weak blue signal under warm
light.

## Limitations

The study covers one unit of one camera at the centre of the frame. The black-on-white target exceeds
the 4:1 contrast of current ISO 12233 charts and the 4:1 to 10:1 that Imatest recommends, which makes
clipping and tone-curve errors more likely. Linearisation assumes a gamma of 0.5 instead of a measured tone curve, which mainly affects
the size of the overshoot in sharpened images. Imatest values were read from the Rescharts
screen.

## Repository

| File | What it does |
|---|---|
| `sfr.py` | Slanted-edge MTF measurement, self-test and synthetic test images |
| `capture_facecam.py` | Captures and averages frames, checks exposure and movement |
| `make_figures.py` | Makes the figures in this README from the data files |
| `slanted_edge_target.pdf` | Printable target (black and 4:1 grey versions) |
| `captures/` | Captured frames: `_avg16.png` (16-frame average, measured) and `_single.png` |
| `data/results.csv` | All `sfr.py` measurements |
| `data/imatest_results.csv` | Imatest readouts for the same images |
| `figures/` | Figures used in this README |

```bash
pip install numpy scipy pandas pillow matplotlib opencv-python

python sfr.py selftest
python capture_facecam.py --out facecam_default --note "ISO 275, 1/50 s, sharpness default, NR off"
python sfr.py measure captures/facecam_*_avg16.png --roi 1009 444 100 160 --csv data/results.csv --plot-dir plots
python sfr.py measure captures/facecam_*_avg16.png --roi 846 360 160 100 --csv data/results.csv --plot-dir plots
python make_figures.py --curves plots --setup-image captures/facecam_default_01_single.png
```

## References

- ISO 12233, Photography: Electronic still picture imaging, Resolution and spatial frequency responses
- Peter D. Burns, sfrmat, the reference implementation of ISO 12233: burnsdigitalimaging.com/software/sfrmat
- Imatest documentation, Slanted-edge SFR: docs.imatest.com
- Frans van den Bergh, MTF Mapper: sourceforge.net/projects/mtfmapper
