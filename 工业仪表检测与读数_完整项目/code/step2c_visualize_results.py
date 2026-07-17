"""
Step 2c: 训练结果可视化
=========================
读取训练日志，绘制 loss 曲线、PR 曲线、检测效果图等
供实验报告使用
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import os

# ========== 配置 ==========
RUN_DIR = "runs/detect/runs/detect/yolo11n_meter"
OUTPUT_DIR = "report_figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150

import sys
if sys.stdout.encoding != 'utf-8' and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

print("=" * 60)
print("训练结果可视化")
print("=" * 60)

# 检查结果是否存在
results_csv = f"{RUN_DIR}/results.csv"
if not os.path.exists(results_csv):
    print(f"! 结果文件不存在: {results_csv}")
    print("  请先完成训练再运行此脚本")
    exit(1)

# 读取训练日志
df = pd.read_csv(results_csv)
print(f"\n训练日志共 {len(df)} 行 (epochs)")

# ============================================================
# 1. Loss 曲线
# ============================================================
print("\n1. 绘制 Loss 曲线...")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# 训练 Loss
for ax, loss_name, title, color in [
    (axes[0], 'train/box_loss', '边界框损失 (Box Loss)', '#e74c3c'),
    (axes[1], 'train/cls_loss', '分类损失 (Cls Loss)', '#3498db'),
    (axes[2], 'train/dfl_loss', 'DFL 损失', '#2ecc71'),
]:
    ax.plot(df['epoch'], df[loss_name], color=color, linewidth=2, marker='o', markersize=3)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title(title, fontweight='bold')
    ax.grid(True, alpha=0.3)
    # 标注最佳值
    min_val = df[loss_name].min()
    min_epoch = df.loc[df[loss_name].idxmin(), 'epoch']
    ax.annotate(f'min={min_val:.4f}\nepoch={min_epoch:.0f}',
                xy=(min_epoch, min_val),
                xytext=(min_epoch-2, min_val+0.05),
                fontsize=9, color='darkred',
                arrowprops=dict(arrowstyle='->', color='gray'))

plt.suptitle('YOLOv11n 训练 Loss 曲线 (工业仪表检测)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/training_loss_curves.png", dpi=200, bbox_inches='tight')
plt.close()
print(f"  ✓ 保存 Loss 曲线: {OUTPUT_DIR}/training_loss_curves.png")

# ============================================================
# 2. 验证 Loss + 合并图
# ============================================================
print("\n2. 绘制验证 Loss 曲线...")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, loss_name, title, color in [
    (axes[0], 'val/box_loss', '验证 Box Loss', '#c0392b'),
    (axes[1], 'val/cls_loss', '验证 Cls Loss', '#2980b9'),
    (axes[2], 'val/dfl_loss', '验证 DFL Loss', '#27ae60'),
]:
    if loss_name in df.columns:
        ax.plot(df['epoch'], df[loss_name], color=color, linewidth=2, marker='s', markersize=3)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title(title, fontweight='bold')
        ax.grid(True, alpha=0.3)

plt.suptitle('YOLOv11n 验证集 Loss 曲线', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/val_loss_curves.png", dpi=200, bbox_inches='tight')
plt.close()
print(f"  ✓ 保存验证 Loss 曲线: {OUTPUT_DIR}/val_loss_curves.png")

# ============================================================
# 3. 训练+验证 Loss 对比图 (报告最常用)
# ============================================================
print("\n3. 绘制训练/验证 Loss 对比图...")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for i, (loss_key, title) in enumerate([
    ('box_loss', '边界框损失'),
    ('cls_loss', '分类损失'),
    ('dfl_loss', 'DFL 损失'),
]):
    ax = axes[i]
    ax.plot(df['epoch'], df[f'train/{loss_key}'], label='训练集', color='#3498db', linewidth=2)
    if f'val/{loss_key}' in df.columns:
        ax.plot(df['epoch'], df[f'val/{loss_key}'], label='验证集', color='#e74c3c', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title(title, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.suptitle('YOLOv11n 训练/验证 Loss 对比', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/loss_comparison.png", dpi=200, bbox_inches='tight')
plt.close()
print(f"  ✓ 保存 Loss 对比图: {OUTPUT_DIR}/loss_comparison.png")

# ============================================================
# 4. mAP 和指标曲线
# ============================================================
print("\n4. 绘制 mAP 和指标曲线...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

metrics = [
    (axes[0, 0], ['metrics/mAP50(B)', 'metrics/mAP50-95(B)'], 'mAP 曲线',
     ['#2ecc71', '#e67e22'], ['mAP50', 'mAP50-95']),
    (axes[0, 1], ['metrics/precision(B)'], 'Precision 曲线', ['#3498db'], ['Precision']),
    (axes[1, 0], ['metrics/recall(B)'], 'Recall 曲线', ['#e74c3c'], ['Recall']),
]

for ax, cols, title, colors, labels in metrics:
    for col, color, label in zip(cols, colors, labels):
        if col in df.columns:
            ax.plot(df['epoch'], df[col], color=color, linewidth=2,
                    marker='o' if 'mAP' in col else 's', markersize=3, label=label)
            # 标注最终/最佳值
            best_val = df[col].max()
            best_epoch = df.loc[df[col].idxmax(), 'epoch']
            ax.annotate(f'{label}={best_val:.4f}\n@epoch {best_epoch:.0f}',
                       xy=(best_epoch, best_val),
                       fontsize=8, color=color,
                       arrowprops=dict(arrowstyle='->', color=color, lw=0.5))
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Score')
    ax.set_title(title, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)

# 第四个图：学习率曲线
if 'lr/pg0' in df.columns:
    ax = axes[1, 1]
    ax.plot(df['epoch'], df['lr/pg0'], color='#9b59b6', linewidth=2, label='lr')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Learning Rate')
    ax.set_title('学习率变化 (Cosine LR)', fontweight='bold')
    ax.grid(True, alpha=0.3)

plt.suptitle('YOLOv11n 训练指标曲线', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/metrics_curves.png", dpi=200, bbox_inches='tight')
plt.close()
print(f"  ✓ 保存指标曲线: {OUTPUT_DIR}/metrics_curves.png")

# ============================================================
# 5. 检测结果可视化 (从 val_batch 复制)
# ============================================================
print("\n5. 整理检测结果示例...")

val_pred_files = [f for f in os.listdir(RUN_DIR) if f.startswith('val_batch') and 'pred' in f]
val_label_files = [f for f in os.listdir(RUN_DIR) if f.startswith('val_batch') and 'labels' in f]

print(f"  找到 {len(val_pred_files)} 个预测结果图, {len(val_label_files)} 个标注图")

# 拼接对比图
if val_pred_files and val_label_files:
    fig, axes = plt.subplots(len(val_pred_files), 2, figsize=(14, 5*len(val_pred_files)))
    if len(val_pred_files) == 1:
        axes = axes.reshape(1, -1)

    for i, (pred_f, label_f) in enumerate(zip(sorted(val_pred_files), sorted(val_label_files))):
        pred_img = plt.imread(f"{RUN_DIR}/{pred_f}")
        label_img = plt.imread(f"{RUN_DIR}/{label_f}")

        axes[i, 0].imshow(label_img)
        axes[i, 0].set_title(f"真实标注 (Ground Truth) Batch {i}", fontsize=10)
        axes[i, 0].axis('off')

        axes[i, 1].imshow(pred_img)
        axes[i, 1].set_title(f"模型预测 (Prediction) Batch {i}", fontsize=10)
        axes[i, 1].axis('off')

    plt.suptitle('YOLOv11n 检测结果: 预测 vs 真实', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/detection_results.png", dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  ✓ 保存检测结果对比: {OUTPUT_DIR}/detection_results.png")

# 复制 Ultralytics 自动生成的图表
import shutil
auto_plots = ['BoxPR_curve.png', 'BoxF1_curve.png', 'labels.jpg', 'confusion_matrix.png']
for plot in auto_plots:
    src = f"{RUN_DIR}/{plot}"
    if os.path.exists(src):
        dst = f"{OUTPUT_DIR}/yolo_{plot}"
        shutil.copy2(src, dst)
        print(f"  ✓ 复制 {plot} -> {OUTPUT_DIR}/yolo_{plot}")

# ============================================================
# 6. 训练总结
# ============================================================
print("\n" + "=" * 60)
print("6. 训练指标总结")
print("=" * 60)

best_idx = df['metrics/mAP50(B)'].idxmax() if 'metrics/mAP50(B)' in df.columns else len(df)-1
last_idx = len(df) - 1

print(f"\n最佳模型 (epoch {df.loc[best_idx, 'epoch']:.0f}):")
for col in ['metrics/precision(B)', 'metrics/recall(B)',
            'metrics/mAP50(B)', 'metrics/mAP50-95(B)']:
    if col in df.columns:
        print(f"  {col}: {df.loc[best_idx, col]:.4f}")

print(f"\n最终模型 (epoch {df.loc[last_idx, 'epoch']:.0f}):")
for col in ['train/box_loss', 'train/cls_loss', 'train/dfl_loss',
            'metrics/precision(B)', 'metrics/recall(B)',
            'metrics/mAP50(B)', 'metrics/mAP50-95(B)']:
    if col in df.columns:
        print(f"  {col}: {df.loc[last_idx, col]:.4f}")

# 保存摘要
summary = f"""
============================================================
          YOLOv11n 训练报告 - 工业仪表检测
============================================================

【训练配置】
  模型: yolo11n (2.59M 参数, 6.4 GFLOPs)
  输入尺寸: 320 x 320
  批次大小: 4
  优化器: AdamW (auto)
  学习率: Cosine annealing
  数据增强: Mosaic, MixUp, HSV, 翻转等
  Epochs: {len(df)}

【训练过程】
  总耗时: 约 {df['time'].iloc[-1]/60:.0f} 分钟
  平均每轮: {df['time'].diff().mean():.0f} 秒

【最佳性能】
  Precision: {df['metrics/precision(B)'].max():.4f}
  Recall: {df['metrics/recall(B)'].max():.4f}
  mAP50: {df['metrics/mAP50(B)'].max():.4f}
  mAP50-95: {df['metrics/mAP50-95(B)'].max():.4f}

【最终性能】
  Box Loss: {df['train/box_loss'].iloc[-1]:.4f}
  Cls Loss: {df['train/cls_loss'].iloc[-1]:.4f}
  DFL Loss: {df['train/dfl_loss'].iloc[-1]:.4f}
  Precision: {df['metrics/precision(B)'].iloc[-1]:.4f}
  Recall: {df['metrics/recall(B)'].iloc[-1]:.4f}
  mAP50: {df['metrics/mAP50(B)'].iloc[-1]:.4f}
  mAP50-95: {df['metrics/mAP50-95(B)'].iloc[-1]:.4f}
"""

with open(f"{OUTPUT_DIR}/training_summary.txt", 'w', encoding='utf-8') as f:
    f.write(summary)

print(summary)
print(f"\n完整训练摘要已保存: {OUTPUT_DIR}/training_summary.txt")
print(f"\n所有训练报告素材已保存至: {OUTPUT_DIR}/")
