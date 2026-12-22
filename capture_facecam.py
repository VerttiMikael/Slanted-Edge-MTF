"""
Capture slanted-edge frames from a webcam (written for the Elgato Facecam).

Set exposure, ISO, sharpness and noise reduction in Elgato Studio / Camera Hub
first and save them to the camera. This script does NOT change camera settings;
it only asks for 1920x1080 uncompressed frames.

Usage:
    pip install opencv-python numpy
    python capture_facecam.py --camera 0 --out facecam_sharp50 --note "ISO 100, 1/100 s, sharpness 50, NR off"

Live preview keys:
    SPACE  capture (saves one single frame and an average of --frames frames)
    q/ESC  quit

Files written per capture:
    <out>_NN_single.png   one raw frame, 8-bit
    <out>_NN_avg16.png    mean of N frames, 16-bit (less noise; use this one for MTF)
    <out>_NN.json         resolution, pixel format, exposure check and your note
"""
import argparse
import json
import platform
from datetime import datetime

import cv2
import numpy as np


def open_camera(index, width, height, fps):
    system = platform.system()
    backend = {"Windows": cv2.CAP_DSHOW, "Darwin": cv2.CAP_AVFOUNDATION, "Linux": cv2.CAP_V4L2}.get(system, cv2.CAP_ANY)
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {index}. Close Elgato Studio/Camera Hub, Teams, OBS etc. and try again, "
                         f"or try --camera 1.")
    # Ask for an uncompressed pixel format (ignored on macOS, which picks the format itself).
    if system == "Windows":
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUY2"))
    elif system == "Linux":
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    return cap


def fourcc_str(cap):
    v = int(cap.get(cv2.CAP_PROP_FOURCC))
    s = "".join(chr((v >> 8 * i) & 0xFF) for i in range(4))
    if v <= 0 or not s.isprintable() or not s.strip("\x00 "):
        return "unknown (macOS does not report it)"
    return s


def centre(frame):
    h, w = frame.shape[:2]
    return frame[h // 4: 3 * h // 4, w // 4: 3 * w // 4]


def centre_stats(frame):
    """Stats of the central 50 % of the frame (where the target should be).

    dark  = 0.5th percentile of luminance (the black square)
    paper = 95th percentile of luminance (the white paper itself)
    clipped = % of pixels where ANY colour channel is >= 250. Under warm light
              red clips before luminance does, and sharpening halos clip
              before the paper does, so this catches both.
    """
    c = centre(frame)
    y = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
    dark, paper = np.percentile(y, [0.5, 95])
    clipped = float(np.mean(c.max(axis=2) >= 250)) * 100
    crushed = float(np.mean(y <= 3)) * 100
    return float(dark), float(paper), clipped, crushed


def exposure_verdict(dark, paper, clipped, crushed):
    if paper > 235:
        return "TOO BRIGHT: white paper is clipping, lower shutter/ISO"
    if clipped > 0.2:
        return "Paper OK, but sharpening halos clip at the edges: lower exposure a bit"
    if paper < 160:
        return "TOO DARK: raise exposure so white paper is around 200-230"
    if crushed > 0.05:
        return "Blacks crushed: add light or use the grey page"
    return "Exposure OK"


def frame_shift(a, b):
    """Sub-pixel shift between two frames (ECC, translation only), in pixels.

    Noise does not affect this much, unlike a plain pixel difference, so it
    tells you whether the camera or target actually moved.
    """
    ga = cv2.cvtColor(centre(a), cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb = cv2.cvtColor(centre(b), cv2.COLOR_BGR2GRAY).astype(np.float32)
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        _, warp = cv2.findTransformECC(ga, gb, warp, cv2.MOTION_TRANSLATION,
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-5), None, 5)
    except cv2.error:
        return float("nan")
    return float(np.hypot(warp[0, 2], warp[1, 2]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--frames", type=int, default=16, help="frames to average per capture")
    ap.add_argument("--out", default="facecam", help="output file prefix")
    ap.add_argument("--note", default="", help="camera settings to store with the capture")
    args = ap.parse_args()

    cap = open_camera(args.camera, args.width, args.height, args.fps)
    for _ in range(30):  # let auto functions and the stream settle
        cap.read()
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Camera opened but returned no frames.")
    h, w = frame.shape[:2]
    fmt = fourcc_str(cap)
    print(f"Stream: {w}x{h}, pixel format {fmt}")
    if (w, h) != (args.width, args.height):
        print(f"WARNING: asked for {args.width}x{args.height} but got {w}x{h}. Use a USB 3 port.")
    if fmt.upper() in ("MJPG", "MJPEG"):
        print("WARNING: stream is MJPEG (compressed). JPEG artefacts will affect MTF. Use a USB 3 port.")

    n_capture = 0
    win = "slanted edge capture  [SPACE = capture, q = quit]"
    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        dark, paper, clipped, crushed = centre_stats(frame)
        verdict = exposure_verdict(dark, paper, clipped, crushed)
        view = cv2.resize(frame, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        vh, vw = view.shape[:2]
        cv2.rectangle(view, (vw // 4, vh // 4), (3 * vw // 4, 3 * vh // 4), (0, 200, 255), 1)
        cv2.line(view, (vw // 2 - 15, vh // 2), (vw // 2 + 15, vh // 2), (0, 200, 255), 1)
        cv2.line(view, (vw // 2, vh // 2 - 15), (vw // 2, vh // 2 + 15), (0, 200, 255), 1)
        colour = (0, 180, 0) if verdict == "Exposure OK" else (0, 0, 255)
        cv2.putText(view, f"dark {dark:.0f}  paper {paper:.0f}  clipped {clipped:.2f}%", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
        cv2.putText(view, verdict, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
        cv2.imshow(win, view)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key != ord(" "):
            continue

        frames = []
        while len(frames) < args.frames:
            ok, f = cap.read()
            if ok:
                frames.append(f)
        stack = np.stack(frames).astype(np.float64)
        avg16 = np.round(stack.mean(axis=0) * 257).astype(np.uint16)  # 255 -> 65535
        shift = frame_shift(frames[0], frames[-1])
        noise = float(centre(stack.std(axis=0, ddof=1)).mean())  # temporal noise, DN
        dark, paper, clipped, crushed = centre_stats(frames[0])
        verdict = exposure_verdict(dark, paper, clipped, crushed)

        n_capture += 1
        base = f"{args.out}_{n_capture:02d}"
        cv2.imwrite(f"{base}_single.png", frames[0])
        cv2.imwrite(f"{base}_avg16.png", avg16)
        meta = {
            "time": datetime.now().isoformat(timespec="seconds"),
            "resolution": [w, h], "pixel_format": fmt, "frames_averaged": args.frames,
            "centre_dark_p0.5": dark, "centre_paper_p95": paper, "clipped_any_channel_pct": clipped,
            "exposure_check": verdict, "first_to_last_frame_shift_px": shift,
            "temporal_noise_dn": noise, "note": args.note,
        }
        with open(f"{base}.json", "w") as fh:
            json.dump(meta, fh, indent=2)
        print(f"Saved {base}_single.png, {base}_avg16.png  ({verdict})")
        print(f"  shift first->last frame {shift:.3f} px, temporal noise {noise:.2f} DN")
        if shift > 0.1:
            print("  WARNING: the image moved during the capture. Check the mount and don't touch the desk.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
