"""
Step 5: Gradio Web UI — 工业仪表检测与读数 Demo
==================================================
一键上传图片，查看：YOLO检测 → 指针角度 → OCR读数 全流程
"""

import os, sys, math, tempfile, time
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter1d
import gradio as gr

# ── 路径 ──
BASE = os.path.dirname(os.path.abspath(__file__))
YOLO_WEIGHTS = os.path.join(BASE, "runs/detect/runs/detect/yolo11n_meter/weights/best.pt")
os.makedirs(os.path.join(BASE, "report_figures"), exist_ok=True)

# ── 加载模型 ──
print("加载 YOLO 模型...")
from ultralytics import YOLO
model = YOLO(YOLO_WEIGHTS)

print("加载 EasyOCR...")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import easyocr
ocr = easyocr.Reader(["en"], gpu=False)

# ── 工具函数 ──

def find_dial_center(gray):
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)
    h, w = gray.shape
    for dp, p1, p2 in [(1.2, 50, 30), (1.5, 40, 25)]:
        circles = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT, dp=dp,
            minDist=100, param1=p1, param2=p2,
            minRadius=max(w, h) // 4, maxRadius=max(w, h) // 2 + 20)
        if circles is not None:
            c = np.round(circles[0][0]).astype(int)
            return (c[0], c[1]), c[2]
    return (w // 2, h // 2), min(w, h) // 2

def detect_pointer_angle(img, center):
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
    edges = cv2.Canny(blurred, 20, 80)
    inv = 255 - blurred
    cx, cy = center
    sr = int(min(h, w) * 0.4)
    resp = []
    for deg in range(360):
        ar = math.radians(deg)
        dx, dy = math.cos(ar), -math.sin(ar)
        total, n = 0, 0
        for r in range(int(sr * 0.05), sr, 2):
            px, py = int(cx + dx * r), int(cy + dy * r)
            if 0 <= px < w and 0 <= py < h:
                total += (inv[py, px] / 255 * 0.6 + edges[py, px] / 255 * 0.4) * min(1.0, r / 40)
                n += 1
        resp.append(total / max(n, 1))
    smoothed = uniform_filter1d(np.array(resp), size=5)
    angle = int(np.argmax(smoothed))
    tip = (int(cx + math.cos(math.radians(angle)) * sr),
           int(cy - math.sin(math.radians(angle)) * sr))
    return angle, tip

def ocr_digits(img, center):
    results = ocr.readtext(img)
    digits = []
    for bbox, text, conf in results:
        tc = text.strip().replace(".", "").replace("-", "")
        if tc.isdigit() and conf > 0.3:
            pts = np.array(bbox)
            cx = pts[:, 0].mean()
            cy = pts[:, 1].mean()
            a = math.degrees(math.atan2(-(cy - center[1]), cx - center[0])) % 360
            digits.append((float(text), a, conf, float(cx), float(cy)))
    return sorted(digits, key=lambda x: x[1])

def compute_reading(angle, digits):
    if len(digits) < 2:
        return None
    for i in range(len(digits) - 1):
        a1, v1 = digits[i][1], digits[i][0]
        a2, v2 = digits[i + 1][1], digits[i + 1][0]
        if a1 <= angle <= a2:
            r = (angle - a1) / (a2 - a1) if a2 != a1 else 0
            return v1 + r * (v2 - v1)
    return None


# ── 核心处理函数 ──

def process_image(upload):
    if upload is None:
        return None, "请上传一张图片", None

    img_rgb = np.array(Image.open(upload).convert("RGB"))
    h0, w0 = img_rgb.shape[:2]

    t0 = time.time()

    # 1. YOLO 检测
    dets = model(img_rgb, conf=0.25, device="cpu", verbose=False)[0]
    boxes = dets.boxes
    t1 = time.time()

    # 2. 对每个仪表做指针检测 + OCR
    results_list = []
    canvas = img_rgb.copy()

    if len(boxes) == 0:
        # 整图直接分析
        center, radius = find_dial_center(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY))
        angle, tip = detect_pointer_angle(img_rgb, center)
        digits = ocr_digits(img_rgb, center)
        reading = compute_reading(angle, digits)
        cv2.circle(canvas, center, 6, (0, 255, 255), -1)
        cv2.line(canvas, center, tip, (255, 0, 0), 3)
        for num, a, conf, cx, cy in digits:
            cv2.putText(canvas, f"{num:.0f}", (int(cx) - 10, int(cy) + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        results_list.append((f"仪表 (整图)", angle, len(digits), reading))
    else:
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = box.conf[0]
            # padding
            pad = 15
            x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
            x2, y2 = min(w0, x2 + pad), min(h0, y2 + pad)
            crop = img_rgb[y1:y2, x1:x2]

            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)

            center, _ = find_dial_center(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY))
            angle, tip = detect_pointer_angle(crop, center)
            digits = ocr_digits(crop, center)
            reading = compute_reading(angle, digits)

            # 在原图上标注
            abs_center = (center[0] + x1, center[1] + y1)
            abs_tip = (tip[0] + x1, tip[1] + y1)
            cv2.circle(canvas, abs_center, 5, (0, 255, 255), -1)
            cv2.line(canvas, abs_center, abs_tip, (255, 0, 0), 3)

            r_text = f"{reading:.1f}" if reading else "N/A"
            label = f"M{i + 1}: {r_text}  ({angle}deg)"
            cv2.putText(canvas, label, (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            results_list.append((f"仪表 {i + 1} (conf={conf:.2f})", angle, len(digits), reading))

    elapsed = time.time() - t0

    # 构建结果文本
    lines = [f"⏱ 处理时间: {elapsed * 1000:.0f} ms", "─" * 30]
    for name, angle, nd, reading in results_list:
        r_str = f"{reading:.1f}" if reading else "⚠ 无法读数"
        lines.append(f"📊 {name}")
        lines.append(f"   指针角度: {angle}°")
        lines.append(f"   OCR 数字: {nd} 个")
        lines.append(f"   读数: {r_str}")
    lines.append(f"─" * 30)
    lines.append(f"✅ 检测到 {len(boxes) if len(boxes) > 0 else 1} 个仪表")

    return canvas, "\n".join(lines), upload


# ── Gradio 界面 ──

title = "工业仪表检测与读数 Demo"
desc = """
上传一张工业仪表照片（压力表、温度表等），系统自动完成：
1. **YOLOv11n** 目标检测 → 定位仪表
2. **径向扫描** → 检测指针角度
3. **EasyOCR** → 识别刻度数字
4. 线性插值 → 计算读数值
"""

demo = gr.Interface(
    fn=process_image,
    inputs=gr.Image(type="filepath", label="上传仪表图片"),
    outputs=[
        gr.Image(type="numpy", label="检测结果"),
        gr.Textbox(label="分析报告", lines=12),
        gr.Image(type="filepath", label="原图"),
    ],
    title=title,
    description=desc,
    examples=[
        ["datasets/meter_seg/images/train/456.jpg"],
        ["datasets/meter_seg/images/train/630.jpg"],
        ["datasets/meter_seg/images/train/693.jpg"],
        ["datasets/yolo_meter_det/val/images/20190822_105.jpg"],
    ],
)

if __name__ == "__main__":
    print("=" * 50)
    print("启动 Gradio Web UI...")
    print("打开浏览器访问: http://127.0.0.1:7860")
    print("=" * 50)
    demo.launch(share=False, show_error=True)
