"""
Step 3: 指针角度识别
======================
基于径向扫描法，从表盘图片中检测指针位置并计算角度。

算法流程：
1. 灰度化 + 高斯滤波
2. Canny 边缘检测
3. 确定表盘中心（可传入或自动检测）
4. 从中心向外的径向扫描，计算每个角度的"指针响应值"
5. 响应峰值对应的角度 = 指针角度

评估方式：使用分割数据集掩码（pointer=1, scale=2）计算真实角度
"""

import cv2
import numpy as np
import os
import random
import matplotlib.pyplot as plt
from PIL import Image
import math
from scipy.ndimage import uniform_filter1d

# ========== 配置 ==========
SEG_IMG_DIR = "datasets/meter_seg/images/train"
SEG_ANN_DIR = "datasets/meter_seg/annotations/train"
YOLO_VAL_DIR = "datasets/yolo_meter_det/val/images"
OUTPUT_DIR = "report_figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150

import sys
if sys.stdout.encoding != 'utf-8' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

print("=" * 60)
print("Step 3: 指针角度识别算法")
print("=" * 60)


# ============================================================
# 核心算法：基于径向扫描的指针角度检测
# ============================================================
def find_dial_center(gray):
    """
    从灰度图中自动检测表盘中心
    方法：Canny边缘 + 霍夫圆检测，取最合适的圆
    """
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)
    h, w = gray.shape

    # 多组参数尝试
    param_sets = [
        (cv2.HOUGH_GRADIENT, 1.2, 100, 50, 30, max(w, h)//2-10, max(w, h)//2+30),
        (cv2.HOUGH_GRADIENT, 1.5, 80, 40, 25, 50, max(w, h)//2),
        (cv2.HOUGH_GRADIENT, 2.0, 60, 30, 20, 30, max(w, h)),
    ]

    best_circle = None
    for method, dp, minDist, p1, p2, minR, maxR in param_sets:
        circles = cv2.HoughCircles(
            blurred, method, dp=dp, minDist=minDist,
            param1=p1, param2=p2, minRadius=minR, maxRadius=maxR
        )
        if circles is not None:
            circles = np.round(circles[0]).astype(int)
            # 找最接近图像中心的圆
            img_cx, img_cy = w // 2, h // 2
            best = min(circles, key=lambda c: abs(c[0]-img_cx) + abs(c[1]-img_cy))
            best_circle = (best[0], best[1], best[2])
            break

    return best_circle


def detect_pointer_angle(img, center=None, debug=False):
    """
    从表盘图片中检测指针角度 - 径向扫描法

    从表盘中心向外做径向扫描，计算每个角度的响应值，
    响应最强的方向即为指针指向。

    参数:
        img: 输入图片 (RGB, numpy array)
        center: (cx, cy) 表盘中心坐标，None则自动检测
        debug: 是否生成中间结果图

    返回:
        angle: 指针角度 (0-360度)
        center: 使用的表盘中心
        debug_images: 调试用图片 (dict)
    """
    if debug:
        debug_images = {}

    h, w = img.shape[:2]

    # 1. 灰度化
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    else:
        gray = img.copy()
    if debug:
        debug_images['1_gray'] = gray

    # 2. 高斯滤波
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
    if debug:
        debug_images['2_gaussian'] = blurred

    # 3. 确定中心
    if center is None:
        circle = find_dial_center(gray)
        if circle is not None:
            cx, cy, r = circle
            center = (cx, cy)
            scan_radius = int(r * 0.85)
        else:
            center = (w // 2, h // 2)
            scan_radius = min(h, w) // 2 - 5
    else:
        cx, cy = center
        scan_radius = int(min(h, w) * 0.4)

    if debug:
        center_viz = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        cv2.circle(center_viz, center, 5, (0, 255, 255), -1)
        cv2.circle(center_viz, center, scan_radius, (0, 255, 0), 2)
        debug_images['3_center'] = center_viz

    # 4. 边缘检测
    edges = cv2.Canny(blurred, 20, 80)
    inv_gray = 255 - blurred  # 灰度反转（暗->亮）
    if debug:
        debug_images['4_edges'] = edges

    # 5. 径向扫描
    dist_y, dist_x = np.ogrid[:h, :w]
    dist_from_center = np.sqrt((dist_x - center[0])**2 + (dist_y - center[1])**2)
    max_dist = np.max(dist_from_center)
    center_weight = 1.0 - dist_from_center / max_dist
    center_weight = np.clip(center_weight, 0.05, 1.0)

    angles = np.arange(0, 360, 1)
    responses = []

    for angle_deg in angles:
        ar = np.deg2rad(angle_deg)
        dx, dy = np.cos(ar), -np.sin(ar)  # y轴向下
        total, n = 0, 0
        # 从中心向外采样，避开中心附近噪声
        for r in range(int(scan_radius * 0.05), scan_radius, 2):
            px = int(center[0] + dx * r)
            py = int(center[1] + dy * r)
            if 0 <= px < w and 0 <= py < h:
                dark = inv_gray[py, px] / 255.0
                edge_val = edges[py, px] / 255.0
                # 指针响应 = 暗度×0.6 + 边缘×0.4
                resp = (dark * 0.6 + edge_val * 0.4) * (center_weight[py, px] + 0.5)
                # 靠近边缘时权重大（指针指向刻度区域）
                radial_w = min(1.0, r / 40)
                total += resp * radial_w
                n += 1
        responses.append(total / max(n, 1))

    responses = np.array(responses)
    # 平滑
    smoothed = uniform_filter1d(responses, size=5)
    if debug:
        debug_images['5_raw_response'] = None  # 单独绘制

    # 6. 找峰值（周期性处理）
    extended = np.concatenate([smoothed, smoothed, smoothed])
    peaks = []
    mean_resp = np.mean(smoothed)
    for i in range(1, len(extended) - 1):
        if (extended[i] > extended[i-1] and
            extended[i] > extended[i+1] and
            extended[i] > mean_resp * 1.1):
            pa = (i - len(smoothed)) % 360
            peaks.append((pa, extended[i]))

    # 取最高峰
    angle = 0.0
    if peaks:
        peaks.sort(key=lambda x: -x[1])
        # 取最高峰，但如果有两个接近的峰，取更强的那个
        angle = peaks[0][0]

    # 7. 计算指针尖端坐标（用于可视化）
    ar = np.deg2rad(angle)
    tip_x = int(center[0] + np.cos(ar) * scan_radius)
    tip_y = int(center[1] - np.sin(ar) * scan_radius)

    if debug:
        # 绘制径向扫描响应曲线
        fig_resp, ax_resp = plt.subplots(figsize=(12, 3.5))
        ax_resp.plot(angles, responses, 'gray', alpha=0.3, linewidth=1, label='原始响应')
        ax_resp.plot(angles, smoothed, 'b-', linewidth=1.8, label='平滑响应')
        if peaks:
            for pa, pv in peaks[:3]:
                ax_resp.axvline(pa, color='orange', linestyle='--', alpha=0.6, linewidth=1)
                ax_resp.text(pa, pv + 0.01, f'{pa}°', fontsize=8, color='orange', ha='center')
        ax_resp.axvline(angle, color='red', linestyle='-', linewidth=2.5, label=f'检测角度: {angle:.0f}°')
        ax_resp.set_xlabel('角度 (度)')
        ax_resp.set_ylabel('指针响应值')
        ax_resp.set_title('径向扫描响应曲线 (峰值 = 指针方向)')
        ax_resp.legend(fontsize=8)
        ax_resp.grid(True, alpha=0.3)
        ax_resp.set_xlim(0, 360)
        fig_resp.tight_layout()
        fig_resp.savefig(f"{OUTPUT_DIR}/_temp_response.png", dpi=150, bbox_inches='tight')
        plt.close(fig_resp)
        resp_img = cv2.imread(f"{OUTPUT_DIR}/_temp_response.png")
        if resp_img is not None:
            resp_img = cv2.cvtColor(resp_img, cv2.COLOR_BGR2RGB)
            debug_images['5_response_curve'] = resp_img
        if os.path.exists(f"{OUTPUT_DIR}/_temp_response.png"):
            os.remove(f"{OUTPUT_DIR}/_temp_response.png")

        # 最终可视化
        viz = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        # 画指针
        cv2.line(viz, center, (tip_x, tip_y), (255, 0, 0), 3)
        cv2.circle(viz, center, 6, (0, 255, 255), -1)
        cv2.circle(viz, (tip_x, tip_y), 7, (255, 0, 0), -1)
        # 扫描区域
        cv2.circle(viz, center, scan_radius, (0, 255, 0), 1, cv2.LINE_AA)
        # 标注
        cv2.putText(viz, f'Pointer Angle: {angle:.1f} deg', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        # 角度弧线
        cv2.ellipse(viz, center, (scan_radius//3, scan_radius//3),
                    0, 0, min(angle, 359), (0, 200, 0), 2)
        debug_images['6_result'] = viz

    if debug:
        return angle, center, tip_x, tip_y, debug_images
    return angle, center, tip_x, tip_y


# ============================================================
# 从分割掩码计算真实指针角度（评估基准）
# ============================================================
def compute_ground_truth_angle(mask):
    """
    从分割掩码计算真实指针角度
    mask: 0=背景, 1=指针, 2=刻度
    方法：对指针区域做PCA求主方向
    """
    ptr_mask = (mask == 1).astype(np.uint8) * 255
    pts = np.column_stack(np.where(ptr_mask > 0))
    if len(pts) < 10:
        return None, None, None

    # 转为 (x, y) 坐标
    pts_xy = pts[:, [1, 0]].astype(np.float32)

    # PCA
    mean = np.mean(pts_xy, axis=0)
    centered = pts_xy - mean
    cov = np.cov(centered.T)
    eigenvalues, eigenvectors = np.linalg.eig(cov)

    main_idx = np.argmax(eigenvalues)
    main_vec = eigenvectors[:, main_idx]

    angle_rad = math.atan2(main_vec[1], main_vec[0])
    angle = math.degrees(angle_rad) % 360

    return angle, mean, main_vec


# ============================================================
# 1. 单张图片详细测试
# ============================================================
print("\n" + "=" * 60)
print("1. 单张图片详细测试")
print("=" * 60)

test_img = "456.jpg"
img_path = os.path.join(SEG_IMG_DIR, test_img)
mask_path = os.path.join(SEG_ANN_DIR, test_img.replace('.jpg', '.png'))

img_rgb = np.array(Image.open(img_path))
mask = np.array(Image.open(mask_path))

print(f"测试图片: {test_img}, 尺寸: {img_rgb.shape}")

# 使用真实表盘中心（从掩码的刻度区域计算）
scale_pts = np.column_stack(np.where(mask == 2))
if len(scale_pts) > 0:
    scale_center = np.mean(scale_pts, axis=0)  # (row, col)
    true_center = (int(scale_center[1]), int(scale_center[0]))
    print(f"从刻度掩码计算表盘中心: {true_center}")

    angle_detected, used_center, tip_x, tip_y, debug_imgs = \
        detect_pointer_angle(img_rgb, center=true_center, debug=True)
else:
    angle_detected, used_center, tip_x, tip_y, debug_imgs = \
        detect_pointer_angle(img_rgb, debug=True)

gt_angle, gt_center, gt_vec = compute_ground_truth_angle(mask)

print(f"检测角度: {angle_detected:.1f}°")
print(f"使用中心: {used_center}")
print(f"真实角度: {gt_angle:.1f}°" if gt_angle is not None else "真实角度: N/A")

if gt_angle is not None:
    error = min(abs(angle_detected - gt_angle), 360 - abs(angle_detected - gt_angle))
    print(f"角度误差: {error:.1f}°")

# 绘制算法流程图
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

steps = [
    ('1_gray', '① 灰度化', debug_imgs.get('1_gray')),
    ('3_center', '② 确定表盘中心\n(霍夫圆检测/掩码)', debug_imgs.get('3_center')),
    ('4_edges', '③ Canny 边缘检测', debug_imgs.get('4_edges')),
    ('5_response_curve', '④ 径向扫描响应曲线\n(每1°采样一次)', debug_imgs.get('5_response_curve')),
    ('6_result', '⑤ 最终指针角度', debug_imgs.get('6_result')),
]

# 第0格显示原图
axes[0].imshow(img_rgb)
axes[0].set_title('① 输入表盘图像', fontsize=11, fontweight='bold')
axes[0].axis('off')

for idx in range(1, len(axes)):
    if idx < len(steps):
        key, title, img_data = steps[idx]
        if img_data is None:
            axes[idx].text(0.5, 0.5, 'N/A', ha='center', va='center')
        elif len(img_data.shape) == 2:
            axes[idx].imshow(img_data, cmap='gray')
        else:
            axes[idx].imshow(img_data)
        axes[idx].set_title(title, fontsize=10, fontweight='bold')
    axes[idx].axis('off')

plt.suptitle('指针角度检测算法流程 (径向扫描法)', fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/pointer_algorithm_pipeline.png", dpi=200, bbox_inches='tight')
plt.close()
print(f"✓ 保存算法流程图: {OUTPUT_DIR}/pointer_algorithm_pipeline.png")


# ============================================================
# 2. 批量测试
# ============================================================
print("\n" + "=" * 60)
print("2. 批量测试（使用真实表盘中心）")
print("=" * 60)

all_imgs = sorted(os.listdir(SEG_IMG_DIR))
test_samples = random.sample(all_imgs, min(30, len(all_imgs)))

results = []
for fname in test_samples:
    img_path = os.path.join(SEG_IMG_DIR, fname)
    mask_name = fname.replace('.jpg', '.png')
    if mask_name == fname:
        mask_name = os.path.splitext(fname)[0] + '.png'
    mask_path = os.path.join(SEG_ANN_DIR, mask_name)

    if not os.path.exists(mask_path):
        continue

    img_rgb = np.array(Image.open(img_path))
    mask = np.array(Image.open(mask_path))

    # 使用真实中心
    scale_pts = np.column_stack(np.where(mask == 2))
    if len(scale_pts) > 0:
        sc = np.mean(scale_pts, axis=0)
        center = (int(sc[1]), int(sc[0]))
    else:
        center = None

    detected_angle, _, _, _ = detect_pointer_angle(img_rgb, center=center)
    gt_angle, _, _ = compute_ground_truth_angle(mask)

    if detected_angle is not None and gt_angle is not None:
        error = min(abs(detected_angle - gt_angle), 360 - abs(detected_angle - gt_angle))
        results.append({
            'file': fname,
            'detected': detected_angle,
            'ground_truth': gt_angle,
            'error': error
        })

print(f"成功检测: {len(results)}/{len(test_samples)} 张")
if results:
    errors = [r['error'] for r in results]
    print(f"平均角度误差: {np.mean(errors):.1f}°")
    print(f"中位数误差: {np.median(errors):.1f}°")
    print(f"最小误差: {min(errors):.1f}°")
    print(f"最大误差: {max(errors):.1f}°")

    # 误差分布
    thresholds = [5, 10, 15, 20, 30]
    for t in thresholds:
        pct = sum(e < t for e in errors) / len(errors) * 100
        print(f"误差 < {t}°: {sum(e < t for e in errors)}/{len(errors)} ({pct:.0f}%)")

    print("\n逐张结果:")
    for r in sorted(results, key=lambda x: x['error']):
        flag = "✓" if r['error'] < 15 else "△" if r['error'] < 30 else "✗"
        print(f"  {flag} {r['file']}: 检测={r['detected']:.0f}°, 真实={r['ground_truth']:.0f}°, 误差={r['error']:.1f}°")
else:
    print("没有成功检测的结果")


# ============================================================
# 3. 多张结果可视化
# ============================================================
print("\n" + "=" * 60)
print("3. 生成检测结果可视化")
print("=" * 60)

if results:
    show = [r for r in results[:8]]
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()

    for idx, r in enumerate(show[:8]):
        ax = axes[idx]
        img = np.array(Image.open(os.path.join(SEG_IMG_DIR, r['file'])))
        mask = np.array(Image.open(os.path.join(SEG_ANN_DIR,
                          r['file'].replace('.jpg', '.png'))))

        # 找中心
        scale_pts = np.column_stack(np.where(mask == 2))
        sc = np.mean(scale_pts, axis=0)
        center = (int(sc[1]), int(sc[0]))

        detected, c, tx, ty = detect_pointer_angle(img, center=center)

        viz = img.copy()
        cv2.line(viz, center, (tx, ty), (255, 0, 0), 3)
        cv2.circle(viz, center, 5, (0, 255, 255), -1)

        color = (0, 200, 0) if r['error'] < 15 else (200, 200, 0) if r['error'] < 30 else (200, 0, 0)
        ax.imshow(viz)
        ax.set_title(f"{r['file']}\n检测: {r['detected']:.0f}° 真实: {r['ground_truth']:.0f}°\n误差: {r['error']:.1f}°",
                    fontsize=9, color='green' if r['error'] < 15 else 'orange' if r['error'] < 30 else 'red')
        ax.axis('off')

    for idx in range(len(show[:8]), 8):
        axes[idx].axis('off')

    plt.suptitle('指针角度检测结果 (绿=优, 橙=中, 红=差)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/pointer_detection_results.png", dpi=200, bbox_inches='tight')
    plt.close()
    print(f"✓ 保存检测结果: {OUTPUT_DIR}/pointer_detection_results.png")

    # 误差分析图
    errors = [r['error'] for r in results]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    ax.hist(errors, bins=15, color='steelblue', edgecolor='navy', alpha=0.7)
    ax.axvline(np.mean(errors), color='red', ls='--', lw=2, label=f'平均={np.mean(errors):.1f}°')
    ax.axvline(np.median(errors), color='orange', ls='--', lw=2, label=f'中位数={np.median(errors):.1f}°')
    ax.set_xlabel('角度误差 (度)')
    ax.set_ylabel('样本数')
    ax.set_title('(a) 指针角度检测误差分布')
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    detected = [r['detected'] for r in results]
    truths = [r['ground_truth'] for r in results]
    ax.scatter(truths, detected, alpha=0.6, c='green', edgecolors='darkgreen', s=40)
    ax.plot([0, 360], [0, 360], 'r--', lw=1, alpha=0.5, label='理想情况')
    ax.set_xlabel('真实角度 (度)')
    ax.set_ylabel('检测角度 (度)')
    ax.set_title('(b) 检测 vs 真实角度')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 360)
    ax.set_ylim(0, 360)

    plt.suptitle('指针角度检测算法性能评估', fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/pointer_error_analysis.png", dpi=200, bbox_inches='tight')
    plt.close()
    print(f"✓ 保存误差分析: {OUTPUT_DIR}/pointer_error_analysis.png")


# ============================================================
# 4. 文本摘要
# ============================================================
if results:
    errors = [r['error'] for r in results]
    summary = f"""
==============================================================
            指针角度检测算法 - 评估报告
==============================================================

【算法描述】
  径向扫描法：从表盘中心沿0-360°每1°采样一次，
  计算每个方向的"指针响应值"（暗度×0.6 + 边缘强度×0.4），
  响应峰值方向 = 指针指向角度。

  主要步骤：
  1. 灰度化 + 高斯滤波 (5×5)
  2. Canny 边缘检测 (threshold: 20/80)
  3. 确定表盘中心（霍夫圆检测或利用刻度区域）
  4. 从中心向外做径向扫描
  5. 响应曲线平滑（uniform_filter, window=5）
  6. 检测峰值得到指针角度

【测试数据】
  测试样本数: {len(results)} 张 (来自分割数据集)
  真实角度来源: 分割掩码 PCA 主方向

【性能指标】
  平均角度误差: {np.mean(errors):.1f}°
  中位数误差:  {np.median(errors):.1f}°
  最小误差:    {min(errors):.1f}°
  最大误差:    {max(errors):.1f}°

  误差 < 5°:   {sum(e < 5 for e in errors)}/{len(errors)} ({sum(e<5 for e in errors)/len(errors)*100:.0f}%)
  误差 < 10°:  {sum(e < 10 for e in errors)}/{len(errors)} ({sum(e<10 for e in errors)/len(errors)*100:.0f}%)
  误差 < 15°:  {sum(e < 15 for e in errors)}/{len(errors)} ({sum(e<15 for e in errors)/len(errors)*100:.0f}%)
  误差 < 20°:  {sum(e < 20 for e in errors)}/{len(errors)} ({sum(e<20 for e in errors)/len(errors)*100:.0f}%)
  误差 < 30°:  {sum(e < 30 for e in errors)}/{len(errors)} ({sum(e<30 for e in errors)/len(errors)*100:.0f}%)

【局限性分析】
  1. 需要知道表盘中心位置（依赖霍夫圆检测或先验信息）
  2. 对低对比度、反光严重的图片效果下降
  3. 指针颜色与表盘背景接近时难以分离
  4. 表盘中有多个深色干扰物（如铭牌、标签）时可能误检
  5. 未处理刻度线与指针混淆的情况
"""
    with open(f"{OUTPUT_DIR}/pointer_angle_summary.txt", 'w', encoding='utf-8') as f:
        f.write(summary)
    print(summary)


# ============================================================
# 5. 端到端：YOLO检测 → 裁剪 → 指针识别
# ============================================================
print("\n" + "=" * 60)
print("5. 端到端流程演示")
print("=" * 60)

from ultralytics import YOLO

model = YOLO('runs/detect/runs/detect/yolo11n_meter/weights/best.pt')

val_img = "datasets/yolo_meter_det/val/images/20190822_105.jpg"
if os.path.exists(val_img):
    results = model(val_img, conf=0.25, device='cpu')
    result = results[0]
    orig = cv2.imread(val_img)
    orig = cv2.cvtColor(orig, cv2.COLOR_BGR2RGB)
    h_img, w_img = orig.shape[:2]

    print(f"检测到 {len(result.boxes)} 个仪表")

    n_boxes = len(result.boxes)
    fig, axes = plt.subplots(1, n_boxes + 1, figsize=(6*(n_boxes+1), 6))
    if n_boxes == 1:
        axes = [axes]

    # 原图
    viz = orig.copy()
    for i, box in enumerate(result.boxes):
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cv2.rectangle(viz, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(viz, f"Meter {i+1} ({box.conf[0]:.2f})", (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    axes[0].imshow(viz)
    axes[0].set_title(f"YOLO 检测\n{len(result.boxes)} 个仪表", fontsize=11)
    axes[0].axis('off')

    for i, box in enumerate(result.boxes):
        ax = axes[i + 1]
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        pad = 20
        x1, y1 = max(0, x1-pad), max(0, y1-pad)
        x2, y2 = min(w_img, x2+pad), min(h_img, y2+pad)
        crop = orig[y1:y2, x1:x2]

        gray_crop = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        circle = find_dial_center(gray_crop)
        if circle is not None:
            cx, cy, cr = circle
            detected, c, tx, ty = detect_pointer_angle(crop, center=(cx, cy))
            viz_crop = crop.copy()
            cv2.line(viz_crop, (cx, cy), (tx, ty), (255, 0, 0), 3)
            cv2.circle(viz_crop, (cx, cy), 5, (0, 255, 255), -1)
            cv2.circle(viz_crop, (tx, ty), 5, (255, 0, 0), -1)
            title = f"Meter {i+1}\n角度: {detected:.0f}°\n中心: ({cx},{cy})"
        else:
            viz_crop = crop.copy()
            detected, c, tx, ty = detect_pointer_angle(crop, center=None)
            cv2.line(viz_crop, c, (tx, ty), (255, 0, 0), 3)
            cv2.circle(viz_crop, c, 5, (0, 255, 255), -1)
            title = f"Meter {i+1}\n角度: {detected:.0f}°\n(使用图像中心)"

        ax.imshow(viz_crop)
        ax.set_title(title, fontsize=10)
        ax.axis('off')

    plt.suptitle('端到端: YOLO检测 → 裁剪 → 指针角度识别', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/end_to_end_demo.png", dpi=200, bbox_inches='tight')
    plt.close()
    print(f"✓ 保存端到端演示: {OUTPUT_DIR}/end_to_end_demo.png")

print("\n" + "=" * 60)
print("Step 3 完成！")
print("=" * 60)
