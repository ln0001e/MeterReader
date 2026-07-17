"""
Step 1: 数据可视化与数据增强
============================
工业仪表检测与读数项目 - 数据集探索

内容：
1. 数据集基本情况统计
2. 样本图片与标注可视化
3. 数据增强实现（亮度/对比度调整 + 高斯模糊 + 马赛克增强）
4. 保存所有图表供实验报告使用
"""

import json
import os
import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image, ImageEnhance, ImageFilter
from collections import Counter
import shutil

# ========== 配置 ==========
DET_ANN = "datasets/meter_det/annotations/instance_train.json"
DET_TEST_ANN = "datasets/meter_det/annotations/instance_test.json"
DET_TRAIN_DIR = "datasets/meter_det/train"
DET_TEST_DIR = "datasets/meter_det/test"

SEG_TRAIN_IMG = "datasets/meter_seg/images/train"
SEG_TRAIN_ANN = "datasets/meter_seg/annotations/train"
SEG_VAL_IMG = "datasets/meter_seg/images/val"
SEG_VAL_ANN = "datasets/meter_seg/annotations/val"

OUTPUT_DIR = "report_figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150

# Fix encoding for Windows console
import sys
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

print("=" * 60)
print("工业仪表检测与读数 - 数据探索报告")
print("=" * 60)


# ============================================================
# 1. 数据集基本情况统计
# ============================================================
print("\n" + "=" * 60)
print("1. 数据集基本情况统计")
print("=" * 60)

with open(DET_ANN, 'r') as f:
    train_data = json.load(f)

with open(DET_TEST_ANN, 'r') as f:
    test_data = json.load(f)

print(f"\n【检测数据集 (meter_det)】")
print(f"  训练集图片数: {len(train_data['images'])}")
print(f"  测试集图片数: {len(test_data['images'])}")
print(f"  类别数: {len(train_data['categories'])}")
for cat in train_data['categories']:
    print(f"    类别: id={cat['id']}, name='{cat['name']}'")
print(f"  总标注框数 (训练集): {len(train_data['annotations'])}")

# 图片尺寸统计
widths = [img['width'] for img in train_data['images']]
heights = [img['height'] for img in train_data['images']]
print(f"  图片尺寸: 全部为 {widths[0]} × {heights[0]}")

# 每张图片的仪表数量分布
img_ann_counts = Counter()
for ann in train_data['annotations']:
    img_ann_counts[ann['image_id']] += 1

count_dist = Counter(img_ann_counts.values())
print(f"  每张图片仪表数量分布:")
for k in sorted(count_dist.keys()):
    print(f"    {k} 个仪表: {count_dist[k]} 张 ({count_dist[k]/len(train_data['images'])*100:.1f}%)")

# 标注框大小统计
bbox_areas = []
bbox_wh = []
for ann in train_data['annotations']:
    bbox = ann['bbox']  # [x, y, w, h]
    w, h = bbox[2], bbox[3]
    bbox_areas.append(w * h)
    bbox_wh.append((w, h))

print(f"  标注框面积范围: {min(bbox_areas):.0f} ~ {max(bbox_areas):.0f} px^2")
print(f"  标注框平均面积: {sum(bbox_areas)/len(bbox_areas):.0f} px^2")
print(f"  标注框宽范围: {min(w for w,h in bbox_wh):.0f} ~ {max(w for w,h in bbox_wh):.0f} px")
print(f"  标注框高范围: {min(h for w,h in bbox_wh):.0f} ~ {max(h for w,h in bbox_wh):.0f} px")

# 分割数据集统计
seg_train_imgs = os.listdir(SEG_TRAIN_IMG)
seg_train_anns = os.listdir(SEG_TRAIN_ANN)
seg_val_imgs = os.listdir(SEG_VAL_IMG)
seg_val_anns = os.listdir(SEG_VAL_ANN)

print(f"\n【分割数据集 (meter_seg)】")
print(f"  训练集: {len(seg_train_imgs)} 张图片 + {len(seg_train_anns)} 张标注掩码")
print(f"  验证集: {len(seg_val_imgs)} 张图片 + {len(seg_val_anns)} 张标注掩码")

# 统计分割标签
for phase, ann_dir in [("train", SEG_TRAIN_ANN), ("val", SEG_VAL_ANN)]:
    labels = set()
    for fname in os.listdir(ann_dir)[:10]:  # sample
        mask = np.array(Image.open(os.path.join(ann_dir, fname)))
        unique_vals = np.unique(mask)
        labels.update(unique_vals.tolist())
    print(f"  {phase} 掩码中的像素值 (样本): {sorted(labels)}")


# ============================================================
# 2. 可视化图表
# ============================================================
print("\n\n" + "=" * 60)
print("2. 生成可视化图表")
print("=" * 60)

# 图1: 每张图片的仪表数量分布柱状图
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# (a) 仪表数量分布
ax = axes[0, 0]
bars = ax.bar(list(count_dist.keys()), list(count_dist.values()),
              color='steelblue', edgecolor='navy')
ax.set_xlabel("每张图片中的仪表数量")
ax.set_ylabel("图片数量")
ax.set_title("(a) 每张图片仪表数量分布")
ax.set_xticks(list(count_dist.keys()))
for bar, val in zip(bars, count_dist.values()):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
            str(val), ha='center', fontsize=10)

# (b) 标注框面积分布直方图
ax = axes[0, 1]
ax.hist(bbox_areas, bins=30, color='coral', edgecolor='darkred', alpha=0.7)
ax.set_xlabel("标注框面积 (px^2)")
ax.set_ylabel("频数")
ax.set_title("(b) 标注框面积分布")

# (c) 标注框宽高散点图
ax = axes[0, 2]
ws = [w for w, h in bbox_wh]
hs = [h for w, h in bbox_wh]
ax.scatter(ws, hs, alpha=0.5, s=10, c='green', edgecolors='darkgreen')
ax.set_xlabel("标注框宽度 (px)")
ax.set_ylabel("标注框高度 (px)")
ax.set_title("(c) 标注框宽高分布")

# (d) 样本数量对比 (det)
ax = axes[1, 0]
categories_det = ['训练集\n(检测)', '测试集\n(检测)', '训练集\n(分割)', '验证集\n(分割)']
counts_det = [len(train_data['images']), len(test_data['images']),
              len(seg_train_imgs), len(seg_val_imgs)]
colors_det = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']
bars = ax.bar(categories_det, counts_det, color=colors_det, edgecolor='gray')
ax.set_ylabel("图片数量")
ax.set_title("(d) 各子数据集样本量对比")
for bar, val in zip(bars, counts_det):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3,
            str(val), ha='center', fontsize=11)

# (e) 标注框宽高比分布
ax = axes[1, 1]
ratios = [w/h for w, h in bbox_wh]
ax.hist(ratios, bins=30, color='mediumpurple', edgecolor='indigo', alpha=0.7)
ax.set_xlabel("宽高比 (w/h)")
ax.set_ylabel("频数")
ax.set_title("(e) 标注框宽高比分布")

# (f) 训练/测试集仪表总数对比
ax = axes[1, 2]
total_train = len(train_data['annotations'])
test_ann_count = len(test_data['annotations'])

categories_ann = ['训练集', '测试集']
ann_counts = [total_train, test_ann_count]
bars = ax.bar(categories_ann, ann_counts, color=['#3498db', '#e74c3c'], edgecolor='gray')
ax.set_ylabel("标注框总数")
ax.set_title("(f) 检测数据集标注框数量")
for bar, val in zip(bars, ann_counts):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
            str(val), ha='center', fontsize=11)

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/dataset_statistics.png", dpi=200, bbox_inches='tight')
plt.close()
print(f"  ✓ 保存统计图表: {OUTPUT_DIR}/dataset_statistics.png")


# ============================================================
# 3. 样本图片可视化 (带标注框)
# ============================================================
print("\n3. 样本图片可视化")

# 构建 image_id -> file_name 映射
img_id_to_fname = {img['id']: img['file_name'] for img in train_data['images']}
# 构建 image_id -> annotations 映射
img_id_to_anns = {}
for ann in train_data['annotations']:
    img_id = ann['image_id']
    if img_id not in img_id_to_anns:
        img_id_to_anns[img_id] = []
    img_id_to_anns[img_id].append(ann)

# 选择样本：单仪表、多仪表
sample_ids = []
single_ids = [img_id for img_id, cnt in img_ann_counts.items() if cnt == 1]
multi_ids = [img_id for img_id, cnt in img_ann_counts.items() if cnt >= 2]

if single_ids:
    sample_ids.append(random.choice(single_ids))
if len(multi_ids) >= 2:
    sample_ids.extend(random.sample(multi_ids, 2))
elif multi_ids:
    sample_ids.extend(multi_ids)

# 可视化样本
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

for idx, img_id in enumerate(sample_ids[:6]):
    ax = axes[idx]
    fname = img_id_to_fname[img_id]
    img_path = os.path.join(DET_TRAIN_DIR, fname)

    if not os.path.exists(img_path):
        ax.text(0.5, 0.5, f"File not found:\n{fname}", ha='center', va='center')
        ax.set_title(f"Image {img_id}")
        continue

    img = plt.imread(img_path)
    ax.imshow(img)

    # 绘制标注框
    anns = img_id_to_anns.get(img_id, [])
    for ann in anns:
        bbox = ann['bbox']
        x, y, w, h = bbox
        rect = patches.Rectangle(
            (x, y), w, h, linewidth=2, edgecolor='lime', facecolor='none'
        )
        ax.add_patch(rect)
        ax.text(x, y-5, f"meter", color='lime', fontsize=10,
                bbox=dict(facecolor='black', alpha=0.5, pad=1))

    ax.set_title(f"样本 {idx+1}: {fname}\n({len(anns)} 个仪表)", fontsize=10)
    ax.axis('off')

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/sample_annotations.png", dpi=200, bbox_inches='tight')
plt.close()
print(f"  ✓ 保存标注可视化: {OUTPUT_DIR}/sample_annotations.png")


# ============================================================
# 4. 分割数据集可视化
# ============================================================
print("\n4. 分割数据集可视化")

seg_samples = random.sample(seg_train_imgs, min(4, len(seg_train_imgs)))
fig, axes = plt.subplots(len(seg_samples), 2, figsize=(10, 4*len(seg_samples)))
if len(seg_samples) == 1:
    axes = axes.reshape(1, -1)

for idx, fname in enumerate(seg_samples):
    # 原图
    img_path = os.path.join(SEG_TRAIN_IMG, fname)
    # 掩码 (同名但 .png)
    mask_name = fname.replace('.jpg', '.png')
    if mask_name == fname:
        # 可能是不同的后缀
        mask_name = os.path.splitext(fname)[0] + '.png'
    mask_path = os.path.join(SEG_TRAIN_ANN, mask_name)

    if not os.path.exists(img_path):
        continue

    img = plt.imread(img_path)
    axes[idx, 0].imshow(img)
    axes[idx, 0].set_title(f"原图 {idx+1}")
    axes[idx, 0].axis('off')

    if os.path.exists(mask_path):
        mask = np.array(Image.open(mask_path))
        axes[idx, 1].imshow(mask, cmap='tab10', vmin=0, vmax=2)
        axes[idx, 1].set_title(f"分割掩码 {idx+1}\n(值: {np.unique(mask)})")
        axes[idx, 1].axis('off')

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/segmentation_samples.png", dpi=200, bbox_inches='tight')
plt.close()
print(f"  ✓ 保存分割可视化: {OUTPUT_DIR}/segmentation_samples.png")


# ============================================================
# 5. 数据增强实现
# ============================================================
print("\n\n" + "=" * 60)
print("5. 数据增强方法实现与示例")
print("=" * 60)

# 读取一张样本图片
sample_img_path = os.path.join(DET_TRAIN_DIR, os.listdir(DET_TRAIN_DIR)[0])
original_img = Image.open(sample_img_path).convert('RGB')

print(f"  使用图片: {os.listdir(DET_TRAIN_DIR)[0]}")
print(f"  原始尺寸: {original_img.size}")

# 定义数据增强函数
def adjust_brightness(img, factor_range=(0.5, 1.5)):
    """调整亮度"""
    factor = random.uniform(*factor_range)
    enhancer = ImageEnhance.Brightness(img)
    return enhancer.enhance(factor), f"亮度调整 (factor={factor:.2f})"

def adjust_contrast(img, factor_range=(0.5, 1.5)):
    """调整对比度"""
    factor = random.uniform(*factor_range)
    enhancer = ImageEnhance.Contrast(img)
    return enhancer.enhance(factor), f"对比度调整 (factor={factor:.2f})"

def gaussian_blur(img, radius_range=(0.5, 3.0)):
    """高斯模糊 - 模拟相机失焦/运动模糊"""
    radius = random.uniform(*radius_range)
    return img.filter(ImageFilter.GaussianBlur(radius=radius)), f"高斯模糊 (radius={radius:.1f})"

def hsv_transform(img):
    """HSV颜色空间变换"""
    img_np = np.array(img)
    import cv2
    hsv = cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV)
    # 随机调整H, S, V
    hsv[:, :, 0] = np.clip(hsv[:, :, 0].astype(int) + random.randint(-10, 10), 0, 179).astype(np.uint8)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1].astype(int) + random.randint(-30, 30), 0, 255).astype(np.uint8)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2].astype(int) + random.randint(-30, 30), 0, 255).astype(np.uint8)
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    return Image.fromarray(rgb), "HSV颜色扰动"

def mosaic_augmentation(img, grid=(2, 2)):
    """
    马赛克增强 - 将4张图片拼成一张
    模拟Ultralytics的Mosaic增强思想
    """
    w, h = img.size
    # 将图片分成 grid[0] x grid[1] 块并打乱
    block_w, block_h = w // grid[0], h // grid[1]
    blocks = []
    for i in range(grid[0]):
        for j in range(grid[1]):
            block = img.crop((j * block_w, i * block_h, (j+1) * block_w, (i+1) * block_h))
            # 对每个块做独立的随机变换
            if random.random() > 0.5:
                block = block.transpose(Image.FLIP_LEFT_RIGHT)
            blocks.append(block)

    random.shuffle(blocks)
    mosaic = Image.new('RGB', (w, h))
    for i, block in enumerate(blocks):
        row, col = divmod(i, grid[0])
        mosaic.paste(block, (col * block_w, row * block_h))
    return mosaic, "马赛克增强 (2×2 块打乱)"

# 应用所有增强
augmentations = [
    adjust_brightness,
    adjust_contrast,
    gaussian_blur,
    hsv_transform,
    mosaic_augmentation,
]

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()

# 原图
axes[0].imshow(original_img)
axes[0].set_title("原始图像", fontsize=12, fontweight='bold')
axes[0].axis('off')

# 各种增强结果
for idx, aug_func in enumerate(augmentations):
    if idx + 1 >= len(axes):
        break
    aug_img, title = aug_func(original_img.copy())
    axes[idx + 1].imshow(aug_img)
    axes[idx + 1].set_title(title, fontsize=10)
    axes[idx + 1].axis('off')

plt.suptitle("数据增强方法对比 (工业仪表检测)", fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/data_augmentation.png", dpi=200, bbox_inches='tight')
plt.close()
print(f"  ✓ 保存数据增强对比图: {OUTPUT_DIR}/data_augmentation.png")

# 额外: 展示多张图片的批量增强效果
print("\n  批量增强示例 (多张图片的亮度/对比度调整):")
fig, axes = plt.subplots(3, 3, figsize=(15, 12))

batch_imgs = [Image.open(os.path.join(DET_TRAIN_DIR, f)).convert('RGB')
              for f in sorted(os.listdir(DET_TRAIN_DIR))[:3]]

for row, img in enumerate(batch_imgs):
    # 原图
    axes[row, 0].imshow(img)
    axes[row, 0].set_title(f"原图 {row+1}")
    axes[row, 0].axis('off')

    # 亮度增强
    bright, _ = adjust_brightness(img, (1.3, 1.3))
    axes[row, 1].imshow(bright)
    axes[row, 1].set_title(f"亮度+30%")
    axes[row, 1].axis('off')

    # 对比度+模糊
    contrast, _ = adjust_contrast(img, (1.4, 1.4))
    blur, _ = gaussian_blur(contrast, (1.0, 1.0))
    axes[row, 2].imshow(blur)
    axes[row, 2].set_title(f"对比度+40%\n+高斯模糊")
    axes[row, 2].axis('off')

plt.suptitle("组合增强效果展示", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/batch_augmentation.png", dpi=200, bbox_inches='tight')
plt.close()
print(f"  ✓ 保存组合增强效果图: {OUTPUT_DIR}/batch_augmentation.png")


# ============================================================
# 6. 保存增强后图片 (单独保存供报告使用)
# ============================================================
print("\n6. 保存增强示例图片")

aug_samples_dir = f"{OUTPUT_DIR}/augmentation_samples"
os.makedirs(aug_samples_dir, exist_ok=True)

# 保存原图
original_img.save(f"{aug_samples_dir}/00_original.jpg")
print(f"  ✓ 保存原图: {aug_samples_dir}/00_original.jpg")

# 保存各种增强结果
for name, aug_func, factor in [
    ("brightness_low", adjust_brightness, (0.6, 0.6)),
    ("brightness_high", adjust_brightness, (1.4, 1.4)),
    ("contrast_low", adjust_contrast, (0.6, 0.6)),
    ("contrast_high", adjust_contrast, (1.4, 1.4)),
    ("gaussian_blur", gaussian_blur, (2.0, 2.0)),
    ("hsv_transform", hsv_transform, None),
]:
    if factor is not None:
        aug_img, _ = aug_func(original_img.copy(), factor)
    else:
        aug_img, _ = aug_func(original_img.copy())
    aug_img.save(f"{aug_samples_dir}/01_{name}.jpg")
    print(f"  ✓ 保存: {aug_samples_dir}/01_{name}.jpg")

# 保存一张带标注框的增强版
img_np = np.array(original_img)
fig, ax = plt.subplots(1, 1, figsize=(10, 6))
ax.imshow(img_np)

# 找对应标注
first_img_id = list(train_data['images'])[0]['id']
first_fname = train_data['images'][0]['file_name']
for ann in train_data['annotations']:
    if ann['image_id'] == first_img_id:
        bbox = ann['bbox']
        rect = patches.Rectangle((bbox[0], bbox[1]), bbox[2], bbox[3],
                                  linewidth=2, edgecolor='lime', facecolor='none')
        ax.add_patch(rect)

ax.set_title("检测标注示例 (COCO格式边界框)", fontsize=12)
ax.axis('off')
plt.tight_layout()
plt.savefig(f"{aug_samples_dir}/02_with_bbox.jpg", dpi=200, bbox_inches='tight')
plt.close()
print(f"  ✓ 保存带标注框图片: {aug_samples_dir}/02_with_bbox.jpg")


# ============================================================
# 7. 生成完整报告概要
# ============================================================
print("\n\n" + "=" * 60)
print("数据探索完成! 生成报告素材清单")
print("=" * 60)

report_files = [
    "dataset_statistics.png - 数据集统计图表 (样本量、bbox分布、宽高比等)",
    "sample_annotations.png - 样本图片标注可视化",
    "segmentation_samples.png - 分割数据集原图+掩码对比",
    "data_augmentation.png - 5种数据增强方法效果对比",
    "batch_augmentation.png - 组合增强效果展示",
    "augmentation_samples/ - 单独保存的增强对比图片",
]
for f in report_files:
    print(f"  • {f}")

# 写一个文本摘要
summary = f"""
================================================================================
                    工业仪表检测数据集 - 数据探索摘要
================================================================================

【数据集来源】
  百度飞桨 PaddleX 工业仪表读数数据集
  检测数据集 (meter_det): COCO格式标注
  分割数据集 (meter_seg): PNG掩码标注

【检测数据集 (meter_det)】
  ┌──────────────────────┬──────────┐
  │ 指标                  │ 数值      │
  ├──────────────────────┼──────────┤
  │ 训练集图片数           │ {len(train_data['images'])}      │
  │ 测试集图片数           │ {len(test_data['images'])}       │
  │ 训练集标注框总数       │ {len(train_data['annotations'])}      │
  │ 类别                  │ meter (工业仪表) │
  │ 图片分辨率             │ {widths[0]} × {heights[0]}      │
  │ 平均每图仪表数         │ {len(train_data['annotations'])/len(train_data['images']):.2f} │
  │ 最大单图仪表数         │ {max(img_ann_counts.values())}      │
  │ 平均标注框面积         │ {sum(bbox_areas)/len(bbox_areas):.0f} px^2   │
  └──────────────────────┴──────────┘

【分割数据集 (meter_seg)】
  ┌──────────────────────┬──────────┐
  │ 指标                  │ 数值      │
  ├──────────────────────┼──────────┤
  │ 训练集图片数           │ {len(seg_train_imgs)}      │
  │ 验证集图片数           │ {len(seg_val_imgs)}       │
  │ 标注格式               │ PNG灰度掩码 │
  └──────────────────────┴──────────┘

【数据增强方法】
  实现了以下5种数据增强方法:
  1. 亮度调整 (factor: 0.5~1.5) - 模拟光照变化
  2. 对比度调整 (factor: 0.5~1.5) - 模拟不同拍摄条件
  3. 高斯模糊 (radius: 0.5~3.0) - 模拟相机失焦
  4. HSV颜色扰动 - 模拟色温/饱和度变化
  5. 马赛克增强 (2×2 块打乱) - 提升模型鲁棒性

【生成的报告素材】
  所有图表已保存至 {OUTPUT_DIR}/ 目录
"""

with open(f"{OUTPUT_DIR}/dataset_summary.txt", 'w', encoding='utf-8') as f:
    f.write(summary)

print(summary)
print(f"\n完整摘要已保存至: {OUTPUT_DIR}/dataset_summary.txt")
