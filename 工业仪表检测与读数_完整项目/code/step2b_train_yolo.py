"""
Step 2b: YOLO 模型训练
========================
训练 YOLOv11n 完成工业仪表检测
记录训练过程供实验报告使用
"""

from ultralytics import YOLO
import os
import time
import torch

print("=" * 60)
print("工业仪表检测 - YOLO 模型训练")
print("=" * 60)

# ========== 环境检查 ==========
print(f"\nPyTorch 版本: {torch.__version__}")
print(f"CUDA 可用: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name()}")
else:
    print("使用 CPU 训练 (建议在 GPU 上加速)")

# ========== 训练配置 ==========
# 尝试多种模型尺寸，对比效果
models_to_test = [
    {"name": "yolo11n", "desc": "Nano - 最快, 适合CPU", "imgsz": 320},
]

print("\n" + "=" * 60)
print("训练配置")
print("=" * 60)

for m in models_to_test:
    print(f"\n模型: {m['name']} ({m['desc']})")
    print(f"输入尺寸: {m['imgsz']}×{m['imgsz']}")
    print(f"数据集: datasets/yolo_meter_det/dataset.yaml")
    print(f"批次大小: 4 (CPU友好)")
    print(f"轮数: 50 (含早停)")
    print(f"数据增强: Ultralytics 内置 (Mosaic, MixUp, HSV等)")

    # 加载预训练模型
    print(f"\n加载 {m['name']}.pt ...")
    model = YOLO(f"{m['name']}.pt")

    # 开始计时
    start_time = time.time()

    # 训练
    results = model.train(
        data="datasets/yolo_meter_det/dataset.yaml",
        epochs=50,
        imgsz=m['imgsz'],
        batch=4,
        workers=2,
        device="cpu",
        patience=15,           # early stopping
        lr0=0.01,              # 初始学习率
        lrf=0.01,              # 最终学习率
        warmup_epochs=3,
        cos_lr=True,           # 余弦退火学习率
        augment=True,          # 使用内置数据增强
        mosaic=1.0,            # Mosaic 增强概率
        mixup=0.1,             # MixUp 增强概率
        hsv_h=0.015,           # HSV-Hue 增强
        hsv_s=0.7,             # HSV-Saturation 增强
        hsv_v=0.4,             # HSV-Value 增强
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        project="runs/detect",
        name=m['name'],
        exist_ok=True,
        verbose=True,
        save=True,
        save_period=5,         # 每5轮保存一次 checkpoint
    )

    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"训练完成! 耗时: {elapsed/60:.1f} 分钟")
    print(f"{'='*60}")

    # 在验证集上评估
    print(f"\n在验证集上评估 {m['name']}...")
    val_results = model.val(
        data="datasets/yolo_meter_det/dataset.yaml",
        imgsz=m['imgsz'],
        batch=4,
        device="cpu",
        save_json=True,
        save_hybrid=True,
    )

    print(f"\n验证结果:")
    print(f"  mAP50: {val_results.box.map50:.4f}")
    print(f"  mAP50-95: {val_results.box.map:.4f}")
    print(f"  Precision: {val_results.box.p:.4f}")
    print(f"  Recall: {val_results.box.r:.4f}")

print("\n" + "=" * 60)
print("所有训练完成!")
print("=" * 60)
