"""Test improved pointer detection: morphology + skeleton + connected component analysis"""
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

def detect_pointer_improved(img, center):
    """
    Improved pointer detection:
    1. Extract dark regions (threshold)
    2. Connected component analysis
    3. Score each component: elongate + passes near center + reaches edge
    4. Best component = pointer
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    cx, cy = center

    # -- Step 1: Extract dark regions --
    # Use OTSU to find dark features (pointer + scale markings)
    blur = cv2.GaussianBlur(gray, (5, 5), 1.0)
    _, dark = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # -- Step 2: Morphological clean --
    # Remove small noise
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(dark, cv2.MORPH_OPEN, kernel, iterations=1)

    # -- Step 3: Connected components --
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(cleaned, 8)

    candidates = []
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 50:  # too small
            continue
        if area > h * w * 0.3:  # too large (background)
            continue

        # Get component mask
        comp_mask = (labels == i).astype(np.uint8) * 255

        # Bounding box
        x, y, bw, bh = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], \
                       stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]

        # Elongation (aspect ratio of bounding box)
        aspect = max(bw, bh) / (min(bw, bh) + 1)

        # Compute PCA on component pixels to get principal direction
        pts = np.column_stack(np.where(comp_mask > 0))
        if len(pts) < 10:
            continue
        pts_xy = pts[:, [1, 0]].astype(np.float32)  # (x, y)
        mean_pos = np.mean(pts_xy, axis=0)

        # Distance from component center to dial center
        dist_to_center = np.sqrt((mean_pos[0] - cx)**2 + (mean_pos[1] - cy)**2)

        # Does component pass through center region?
        center_region = int(min(h, w) * 0.12)
        near_center = dist_to_center < center_region

        # PCA for elongation and direction
        centered = pts_xy - mean_pos
        cov = np.cov(centered.T)
        ev, evec = np.linalg.eig(cov)
        main_idx = np.argmax(ev)
        eigen_ratio = ev[main_idx] / (ev[1-main_idx] + 1e-6)  # elongation via eigenvalues

        # Distance from component to center (minimal distance)
        # Check if the line from center passes through this component
        dist_pts = np.sqrt((pts_xy[:, 0] - cx)**2 + (pts_xy[:, 1] - cy)**2)
        min_dist_center = np.min(dist_pts)  # closest point on component to center

        # Component spans from center to edge
        max_dist_center = np.max(dist_pts)
        span_ratio = max_dist_center / (min(h, w) * 0.45)

        # Score: pointer = long, thin, passes near center, spans from center to edge
        score = (
            eigen_ratio * 2.0 +                # elongated
            (aspect * 0.5) +                    # high aspect ratio
            (span_ratio * 3.0) -                # reaches edge
            (min_dist_center * 0.05) +          # starts near center
            (20 if near_center else 0) +        # passes through center
            (dist_to_center * (-0.02))           # centered-ish
        )

        candidates.append((score, i, comp_mask, mean_pos, evec[:, main_idx], eigen_ratio, aspect, min_dist_center, span_ratio))

    if not candidates:
        return None, None

    # Pick best candidate
    candidates.sort(key=lambda x: -x[0])
    best = candidates[0]
    score, idx, comp_mask, mean_pos, main_vec, eigen_ratio, aspect, min_dist, span = best

    # Determine which direction along the principal axis points outward from center
    # Tip = direction away from center
    vec = main_vec
    tip_dir = vec if np.dot(vec, mean_pos - (cx, cy)) > 0 else -vec

    # Calculate pointer angle
    angle = math.degrees(math.atan2(-tip_dir[1], tip_dir[0])) % 360

    return angle, (cx, cy), eigen_ratio, score


# Test all images
for f in ["456.jpg", "630.jpg", "693.jpg"]:
    img = np.array(Image.open(f"datasets/meter_seg/images/train/{f}"))
    mask = np.array(Image.open(f"datasets/meter_seg/annotations/train/{f.replace('.jpg', '.png')}"))

    center = find_center_from_mask(mask)
    if center is None:
        center = (img.shape[1]//2, img.shape[0]//2)

    result = detect_pointer_improved(img, center)

    if result[0] is not None:
        angle, ct, elong, score = result

        # Ground truth from mask
        ptr_pts = np.column_stack(np.where(mask == 1))
        pts_xy = ptr_pts[:, [1, 0]].astype(np.float32)
        m = np.mean(pts_xy, axis=0)
        centered = pts_xy - m
        cov = np.cov(centered.T)
        ev, evec = np.linalg.eig(cov)
        mv = evec[:, np.argmax(ev)]
        gt = math.degrees(math.atan2(-mv[1], mv[0])) % 360
        delta = min(abs(angle - gt), 360 - abs(angle - gt))

        print(f"{f}:")
        print(f"  Improved angle: {angle:.0f}deg | True: {gt:.0f}deg | Delta: {delta:.1f}deg")
        print(f"  Elongation: {elong:.1f} | Score: {score:.1f}")
    else:
        print(f"{f}: NO POINTER DETECTED")
    print()
