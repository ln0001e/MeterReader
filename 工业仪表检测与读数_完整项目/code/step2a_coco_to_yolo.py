"""
Step 2a: COCO → YOLO 格式转换
==============================
将 meter_det 数据集的 COCO JSON 标注转换为 YOLO .txt 格式
"""

import json
import os
import shutil
from pathlib import Path
import random

# ========== 配置 ==========
DET_DIR = "datasets/meter_det"
OUTPUT_DIR = "datasets/yolo_meter_det"

TRAIN_ANN = f"{DET_DIR}/annotations/instance_train.json"
TEST_ANN = f"{DET_DIR}/annotations/instance_test.json"
TRAIN_IMG_SRC = f"{DET_DIR}/train"
TEST_IMG_SRC = f"{DET_DIR}/test"

# YOLO 输出目录
for split in ['train', 'val']:
    os.makedirs(f"{OUTPUT_DIR}/{split}/images", exist_ok=True)
    os.makedirs(f"{OUTPUT_DIR}/{split}/labels", exist_ok=True)

def coco_to_yolo(coco_ann_path, img_src_dir, split_name):
    """将 COCO JSON 转为 YOLO .txt 格式"""
    with open(coco_ann_path, 'r') as f:
        coco = json.load(f)

    # 构建类别映射 (COCO id -> YOLO class id, 从0开始)
    cat_id_to_yolo = {}
    for i, cat in enumerate(coco['categories']):
        cat_id_to_yolo[cat['id']] = i

    # 构建 image_id -> annotations 映射
    img_id_to_anns = {}
    for ann in coco['annotations']:
        img_id = ann['image_id']
        if img_id not in img_id_to_anns:
            img_id_to_anns[img_id] = []
        img_id_to_anns[img_id].append(ann)

    # 处理每张图片
    converted_count = 0
    for img_info in coco['images']:
        img_id = img_info['id']
        file_name = img_info['file_name']
        width = img_info['width']
        height = img_info['height']

        # 复制图片
        src_path = os.path.join(img_src_dir, file_name)
        if not os.path.exists(src_path):
            print(f"  ⚠ 图片不存在: {src_path}")
            continue

        dst_img_path = os.path.join(OUTPUT_DIR, split_name, 'images', file_name)
        shutil.copy2(src_path, dst_img_path)

        # 写 YOLO 标签文件
        label_name = Path(file_name).stem + '.txt'
        label_path = os.path.join(OUTPUT_DIR, split_name, 'labels', label_name)

        anns = img_id_to_anns.get(img_id, [])
        with open(label_path, 'w') as f:
            for ann in anns:
                cat_id = ann['category_id']
                class_id = cat_id_to_yolo.get(cat_id, 0)
                bbox = ann['bbox']  # [x, y, w, h] (COCO format)
                x, y, w, h = bbox

                # 归一化到 [0, 1]
                x_center = (x + w / 2) / width
                y_center = (y + h / 2) / height
                w_norm = w / width
                h_norm = h / height

                f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}\n")

        converted_count += 1

    return converted_count

print("=" * 60)
print("COCO → YOLO 格式转换")
print("=" * 60)

# 转换训练集
print("\n转换训练集...")
train_count = coco_to_yolo(TRAIN_ANN, TRAIN_IMG_SRC, 'train')
print(f"  完成: {train_count} 张图片")

# 转换测试集（作为验证集）
print("\n转换测试集 (作为验证集)...")
val_count = coco_to_yolo(TEST_ANN, TEST_IMG_SRC, 'val')
print(f"  完成: {val_count} 张图片")

# 验证转换结果
print("\n" + "=" * 60)
print("验证 YOLO 格式")
print("=" * 60)

for split in ['train', 'val']:
    imgs = os.listdir(f"{OUTPUT_DIR}/{split}/images")
    labels = os.listdir(f"{OUTPUT_DIR}/{split}/labels")
    print(f"\n{split}:")
    print(f"  图片: {len(imgs)}")
    print(f"  标签: {len(labels)}")

    # 检查标签格式
    if labels:
        sample_label = f"{OUTPUT_DIR}/{split}/labels/{labels[0]}"
        with open(sample_label, 'r') as f:
            content = f.read().strip()
        print(f"  标签示例 ({labels[0]}):")
        for line in content.split('\n')[:3]:
            parts = line.split()
            print(f"    class={parts[0]}, xc={float(parts[1]):.4f}, yc={float(parts[2]):.4f}, w={float(parts[3]):.4f}, h={float(parts[4]):.4f}")

# 创建 dataset.yaml
yaml_content = f"""
# YOLO Dataset Configuration for Industrial Meter Detection
# Paths relative to training script location

train: ../datasets/yolo_meter_det/train/images
val: ../datasets/yolo_meter_det/val/images

# Number of classes
nc: 1

# Class names
names: ['meter']
"""

with open(f"{OUTPUT_DIR}/dataset.yaml", 'w') as f:
    f.write(yaml_content)

print(f"\n✓ dataset.yaml 已创建")
print(yaml_content)
print(f"\n✓ 转换完成! 数据集路径: {OUTPUT_DIR}/")
