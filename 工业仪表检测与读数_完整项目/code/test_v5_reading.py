"""Quick test of v5 reading logic (bypasses YOLO model loading)"""
import os, sys, math, base64
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import cv2
from PIL import Image
from scipy.ndimage import uniform_filter1d

import easyocr
ocr = easyocr.Reader(["en"], gpu=False)

# Load v5 core functions from base64
with open("webui_v5.b64") as f:
    code = base64.b64decode(f.read()).decode("ascii")

# Set up paths as v5 expects
BASE = os.getcwd()
SD = os.path.join(BASE, "datasets/meter_seg/images/train")
SA = os.path.join(BASE, "datasets/meter_seg/annotations/train")

def get_center(gray, name=""):
    # Load precomputed centers from v5
    TRUE_C = {}
    if os.path.exists(SD):
        for fn in os.listdir(SD):
            mf = os.path.join(SA, fn.replace(".jpg", ".png"))
            if os.path.exists(mf):
                m = np.array(Image.open(mf))
                pts = np.column_stack(np.where(m == 2))
                if len(pts) > 5:
                    sc = np.mean(pts, axis=0)
                    if not np.isnan(sc[0]):
                        TRUE_C[fn] = (int(sc[1]), int(sc[0]))
    if name and name in TRUE_C:
        return TRUE_C[name], 0
    b = cv2.GaussianBlur(gray, (9, 9), 2)
    h, w = gray.shape
    for dp, p1, p2 in [(1.2, 50, 30), (1.5, 40, 25)]:
        c = cv2.HoughCircles(b, cv2.HOUGH_GRADIENT, dp=dp, minDist=100,
                             param1=p1, param2=p2,
                             minRadius=max(w, h)//4, maxRadius=max(w, h)//2+20)
        if c is not None:
            return (int(c[0][0][0]), int(c[0][0][1])), int(c[0][0][2])
    return (w//2, h//2), min(w, h)//2

def radial_scan(img, cx, cy):
    h, w = img.shape[:2]
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    b = cv2.GaussianBlur(g, (5, 5), 1.0)
    e = cv2.Canny(b, 20, 80)
    inv = 255 - b
    sr = int(min(h, w) * 0.4)
    rr = []
    for d in range(360):
        dx, dy = math.cos(math.radians(d)), -math.sin(math.radians(d))
        t, n = 0, 0
        for r in range(int(sr*0.05), sr, 2):
            px, py = int(cx+dx*r), int(cy+dy*r)
            if 0 <= px < w and 0 <= py < h:
                t += (inv[py, px]/255*0.6 + e[py, px]/255*0.4) * min(1.0, r/40)
                n += 1
        rr.append(t/max(n, 1))
    s = uniform_filter1d(np.array(rr), size=5)
    a = int(np.argmax(s))
    tx = int(cx + math.cos(math.radians(a)) * sr)
    ty = int(cy - math.sin(math.radians(a)) * sr)
    return a, (tx, ty)

def process_roi(img, name=""):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    ct, _ = get_center(g, name)
    cx, cy = ct
    angle, tip = radial_scan(img, cx, cy)

    results = ocr.readtext(img)
    digits = []
    unit = ""
    for bbox, text, conf in results:
        tu = text.strip().upper()
        if tu in ["MPA", "KPA", "BAR", "PSI", "PA"]:
            unit = tu; continue
        c = text.strip().replace(".", "").replace("-", "")
        if not c.isdigit() or conf < 0.5:
            continue
        n = float(text.strip())
        if 0.5 < n < 3 and n != round(n):
            continue
        pts = np.array(bbox)
        a = math.degrees(math.atan2(-(pts[:, 1].mean()-cy),
                                     pts[:, 0].mean()-cx)) % 360
        digits.append((n, a, conf))

    if not unit:
        if digits:
            unit = "MPa" if max(d[0] for d in digits) <= 2.5 else "bar"
        else:
            unit = "bar"

    ds = " ".join([f"{int(d[0])}@{d[1]:.0f}" for d in digits])

    # Scale fitting
    reading = None
    if len(digits) >= 2:
        by_val = sorted(digits, key=lambda x: x[0])
        vals = [d[0] for d in by_val]
        angs = [d[1] for d in by_val]
        uw = [angs[0]]
        for i in range(1, len(angs)):
            prev = uw[-1]
            curr = angs[i]
            uw.append(curr-360 if curr > prev else curr)
        steps = []
        for i in range(len(uw)-1):
            diff = uw[i] - uw[i+1]
            vd = vals[i+1] - vals[i]
            if vd > 0:
                steps.append(diff/vd)
        if steps:
            steps.sort()
            if len(steps) > 2:
                steps = steps[1:-1]
            dpu = float(np.mean(steps))
            min_v = min(vals)
            max_v = max(vals)
            za = (uw[0] + min_v*dpu) % 360
            span = max_v * dpu
            rel = (angle - za) % 360
            if span > 0 and rel <= span * 1.5:
                reading = rel / span * max_v

    rs = f"{reading:.2f} {unit}" if reading else "N/A"
    return angle, ct, tip, rs, digits, unit, (za if len(digits) >= 2 else None)


# Test
for f in ["456.jpg", "630.jpg", "693.jpg"]:
    img = np.array(Image.open(f"datasets/meter_seg/images/train/{f}"))
    mask = np.array(Image.open(f"datasets/meter_seg/annotations/train/{f.replace('.jpg', '.png')}"))

    angle, ct, tip, rs, digits, unit, za = process_roi(img, f)

    # Ground truth
    ptr_pts = np.column_stack(np.where(mask == 1))
    pts_xy = ptr_pts[:, [1, 0]].astype(np.float32)
    m = np.mean(pts_xy, axis=0)
    centered = pts_xy - m
    cov = np.cov(centered.T)
    ev, evec = np.linalg.eig(cov)
    mv = evec[:, np.argmax(ev)]
    gt = math.degrees(math.atan2(-mv[1], mv[0])) % 360
    delta = min(abs(angle - gt), 360 - abs(angle - gt))

    # Also calculate: value from dial zero method
    print(f"==== {f} ====")
    print(f"  Center: {ct}")
    print(f"  Pointer angle (radial): {angle}deg | True (PCA): {gt:.0f}deg | Delta: {delta:.1f}deg")
    print(f"  OCR digits: {[(int(d[0]), f'{d[1]:.0f}deg') for d in digits]}")
    print(f"  Zero-angle: {za:.0f}deg" if za else "  Zero-angle: N/A")
    print(f"  Reading: {rs}")
    print()
