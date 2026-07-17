"""Test: Hough lines + ray-center scoring for pointer detection"""
import os; os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import numpy as np, cv2, math
from PIL import Image
from scipy.ndimage import uniform_filter1d

def find_center_from_mask(mask):
    pts = np.column_stack(np.where(mask == 2))
    if len(pts) > 5:
        sc = np.mean(pts, axis=0)
        return (int(sc[1]), int(sc[0]))
    return None

def pointer_by_ray_scan(img, center):
    """
    Key idea: scan outward from center at each angle.
    At each angle, we measure:
    - How far from center until we hit a dark pixel (farther = stronger pointer evidence)
    - The darkness of that pixel

    The pointer is dark and long. Scale markings are dark but short.
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
    inv = 255 - blurred  # dark becomes bright
    cx, cy = center
    max_r = int(min(h, w) * 0.45)

    scores = []
    for d in range(360):
        dx = math.cos(math.radians(d))
        dy = -math.sin(math.radians(d))

        # Accumulate darkness along the ray
        total_dark = 0
        n = 0
        longest_dark_run = 0
        current_run = 0

        for r in range(5, max_r, 1):
            px, py = int(cx + dx * r), int(cy + dy * r)
            if not (0 <= px < w and 0 <= py < h):
                break

            val = inv[py, px] / 255.0

            if val > 0.5:  # pixel is dark
                current_run += 1
                total_dark += val
                n += 1
            else:
                longest_dark_run = max(longest_dark_run, current_run)
                current_run = 0

        longest_dark_run = max(longest_dark_run, current_run)

        # Score: pointer has a long continuous dark segment that goes from center outward
        # We want: longest run of dark pixels + darkness intensity
        # Scale markings are short, pointer is long
        avg_dark = total_dark / max(n, 1)
        score = longest_dark_run * sqrt(max(n, 1) / (max_r + 1)) if n > 10 else 0
        scores.append((score, d, longest_dark_run, avg_dark, n))

    # Find best angle
    scores.sort(key=lambda x: -x[0])
    best = scores[0]

    angle = best[1]
    tx = int(cx + math.cos(math.radians(angle)) * max_r * 0.85)
    ty = int(cy - math.sin(math.radians(angle)) * max_r * 0.85)

    return angle, (tx, ty), best[0], best[2]

from math import sqrt

# Test
for f in ["456.jpg", "630.jpg", "693.jpg"]:
    img = np.array(Image.open(f"datasets/meter_seg/images/train/{f}"))
    mask = np.array(Image.open(f"datasets/meter_seg/annotations/train/{f.replace('.jpg', '.png')}"))
    center = find_center_from_mask(mask)

    angle, tip, score, run = pointer_by_ray_scan(img, center)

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

    print(f"{f}: ray_angle={angle}deg true={gt:.0f}deg delta={delta:.1f}deg score={score:.0f} run={run}px")
