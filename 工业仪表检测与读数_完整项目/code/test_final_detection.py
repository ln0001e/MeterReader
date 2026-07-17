"""Final pointer detection: circle-fit center + Hough lines"""
import os; os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import numpy as np, cv2, math
from PIL import Image

def find_center_circle_fit(mask):
    """Fit a circle to scale arc points to get true dial center"""
    pts = np.column_stack(np.where(mask == 2))
    if len(pts) < 10:
        return None, None
    pts_xy = pts[:, [1, 0]].astype(np.float64)
    A = np.column_stack([pts_xy[:, 0]*2, pts_xy[:, 1]*2, np.ones(len(pts_xy))])
    b = pts_xy[:, 0]**2 + pts_xy[:, 1]**2
    sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = int(sol[0]), int(sol[1])
    r = int(math.sqrt(sol[2] + cx**2 + cy**2))
    return (cx, cy), r

def detect_pointer_hough(img, center):
    """Hough line detection with center constraint"""
    h, w = img.shape[:2]
    cx, cy = center
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0.5)
    edges = cv2.Canny(blur, 25, 80)
    max_r = int(min(h, w) * 0.45)

    lines = cv2.HoughLinesP(edges, 1, math.pi/180, threshold=20,
                            minLineLength=max_r//3, maxLineGap=5)

    candidates = []
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            length = math.sqrt((x2-x1)**2 + (y2-y1)**2)
            if length < 15: continue

            # Distance from line to center
            if abs(x2-x1) > 0.01:
                slope = (y2-y1)/(x2-x1)
                intercept = y1 - slope*x1
                dist = abs(slope*cx - cy + intercept) / math.sqrt(slope*slope + 1)
            else:
                dist = abs(cx - x1)

            # Score: prioritize long lines passing near center
            score = length - dist * 2.0

            # Direction: tip = endpoint farther from center
            d1 = math.sqrt((x1-cx)**2 + (y1-cy)**2)
            d2 = math.sqrt((x2-cx)**2 + (y2-cy)**2)
            tip_x, tip_y = (x2, y2) if d2 > d1 else (x1, y1)
            angle = math.degrees(math.atan2(-(tip_y-cy), tip_x-cx)) % 360

            candidates.append((score, angle, length, dist))

    if not candidates:
        return None, None

    candidates.sort(key=lambda x: -x[0])
    return candidates[0][1], candidates[0][2]


# Test
for f in ["456.jpg", "630.jpg", "693.jpg"]:
    img = np.array(Image.open(f"datasets/meter_seg/images/train/{f}"))
    mask = np.array(Image.open(f"datasets/meter_seg/annotations/train/{f.replace('.jpg', '.png')}"))

    center, r = find_center_circle_fit(mask)
    if center is None:
        print(f"{f}: could not find center")
        continue

    angle, length = detect_pointer_hough(img, center)

    # Ground truth from pointer tip
    ptr_pts = np.column_stack(np.where(mask == 1))
    tip = max(ptr_pts, key=lambda p: (p[1]-center[0])**2 + (p[0]-center[1])**2)
    gt = math.degrees(math.atan2(-(tip[0]-center[1]), tip[1]-center[0])) % 360

    if angle is not None:
        delta = min(abs(angle-gt), 360-abs(angle-gt))
        print(f"{f}: angle={angle:.0f}deg len={length:.0f} true={gt:.0f}deg delta={delta:.0f}deg")
        print(f"  center={center} radius={r}")
    else:
        print(f"{f}: no line detected")
