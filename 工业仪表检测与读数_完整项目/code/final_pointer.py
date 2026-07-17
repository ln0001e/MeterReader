"""Final combined approach: radial scan + center weighting + Hough validation"""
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

def pointer_combined(img, center):
    """
    Combine 3 methods and pick the best:
    1. Radial scan (darkness + edges)
    2. Hough lines near center
    3. Ray scan (longest dark run)
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
    edges = cv2.Canny(blurred, 30, 100)
    inv = 255 - blurred
    cx, cy = center
    max_r = int(min(h, w) * 0.45)
    sr = max_r

    # ---- Method 1: Radial scan (weighted by distance from center) ----
    resp1 = []
    for d in range(360):
        dx, dy = math.cos(math.radians(d)), -math.sin(math.radians(d))
        t, n = 0, 0
        for r in range(5, sr, 2):
            px, py = int(cx+dx*r), int(cy+dy*r)
            if 0 <= px < w and 0 <= py < h:
                # Weight: increase weight as we go outward from center
                # But DECAY weight near the edge (to suppress scale markings)
                radial_w = math.exp(-((r - sr*0.5) / (sr*0.3)) ** 2)  # Gaussian centered at mid-radius
                dark = inv[py, px] / 255.0
                edge = edges[py, px] / 255.0
                if dark > 0.3:  # only count if actually dark
                    t += (dark * 0.6 + edge * 0.4) * radial_w
                    n += 1
        resp1.append(t / max(n, 1))

    s1 = uniform_filter1d(np.array(resp1), size=7)
    a1 = int(np.argmax(s1))

    # ---- Method 2: Hough lines passing near center ----
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=25,
                            minLineLength=sr//3, maxLineGap=8)

    best_hough_angle = None
    best_hough_score = -1
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            length = np.sqrt((x2-x1)**2 + (y2-y1)**2)
            if length < sr * 0.2:
                continue

            # Midpoint
            mx, my = (x1+x2)/2, (y1+y2)/2
            dc = np.sqrt((mx-cx)**2 + (my-cy)**2)

            # Distance of line from center point
            # Projection of center onto line
            if abs(x2-x1) > 0.01:
                slope = (y2-y1)/(x2-x1)
                intercept = y1 - slope*x1
                # Distance from (cx,cy) to line
                a, b, c = slope, -1, intercept
                dist = abs(a*cx + b*cy + c) / math.sqrt(a*a + b*b)
            else:
                dist = abs(cx - x1)

            # Score: long line, passing near center
            score = length - dist * 1.0

            if score > best_hough_score:
                best_hough_score = score
                # Determine tip (farther from center)
                d1 = np.sqrt((x1-cx)**2 + (y1-cy)**2)
                d2 = np.sqrt((x2-cx)**2 + (y2-cy)**2)
                if d2 > d1:
                    angle = math.degrees(math.atan2(-(y2-cy), x2-cx)) % 360
                else:
                    angle = math.degrees(math.atan2(-(y1-cy), x1-cx)) % 360
                best_hough_angle = angle

    # ---- Method 3: Longest dark run ----
    resp3 = []
    for d in range(360):
        dx, dy = math.cos(math.radians(d)), -math.sin(math.radians(d))
        in_dark = False
        run = 0
        for r in range(5, sr, 1):
            px, py = int(cx+dx*r), int(cy+dy*r)
            if not (0 <= px < w and 0 <= py < h):
                break
            dark = inv[py, px] / 255.0 > 0.4
            if dark:
                run += 1
                in_dark = True
            elif in_dark:
                break
        resp3.append(run)

    s3 = uniform_filter1d(np.array(resp3), size=5)
    a3 = int(np.argmax(s3))

    # ---- Combine: pick angle with most agreement ----
    angles_with_score = []

    # Radial scan confidence: peak sharpness
    peak1 = s1[a1]
    angles_with_score.append((a1, peak1))

    # Hough confidence
    if best_hough_angle is not None:
        angles_with_score.append((best_hough_angle, best_hough_score * 0.3))

    # Ray scan confidence
    peak3 = s3[a3]
    angles_with_score.append((a3, peak3 * 3))

    # Score each candidate by agreement with others
    candidates = []
    for ang, sc in angles_with_score:
        agreement = 0
        for ang2, sc2 in angles_with_score:
            diff = min(abs(ang - ang2), 360 - abs(ang - ang2))
            if diff < 20:
                agreement += sc2 * (1 - diff/20)
        candidates.append((agreement, ang, sc))

    candidates.sort(key=lambda x: -x[0])
    best_angle = candidates[0][1]

    # Compute tip
    tx = int(cx + math.cos(math.radians(best_angle)) * sr * 0.85)
    ty = int(cy - math.sin(math.radians(best_angle)) * sr * 0.85)

    return best_angle, (tx, ty), s1[a1]


# Test all
for f in ["456.jpg", "630.jpg", "693.jpg"]:
    img = np.array(Image.open(f"datasets/meter_seg/images/train/{f}"))
    mask = np.array(Image.open(f"datasets/meter_seg/annotations/train/{f.replace('.jpg', '.png')}"))
    center = find_center_from_mask(mask)

    angle, tip, conf = pointer_combined(img, center)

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

    print(f"{f}: combined={angle}deg true={gt:.0f}deg delta={delta:.1f}deg conf={conf:.3f}")
