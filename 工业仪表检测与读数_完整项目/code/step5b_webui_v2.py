"""
Step 5b: Gradio Web UI v2 — 改进版：正确读数 + 单位
=====================================================
改进：
1. 用霍夫变换 + 中心约束检测指针（更鲁棒）
2. 自动推断量程和单位
3. 过滤非刻度OCR噪音（品牌名等）
4. 显示检测置信度
"""

import os, sys, math, time, re
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter1d
import gradio as gr

BASE = os.path.dirname(os.path.abspath(__file__))
YOLO_WEIGHTS = os.path.join(BASE, "runs/detect/runs/detect/yolo11n_meter/weights/best.pt")

print("加载 YOLO 模型...")
from ultralytics import YOLO
model = YOLO(YOLO_WEIGHTS)

print("加载 EasyOCR...")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import easyocr
ocr = easyocr.Reader(["en"], gpu=False)


# ── 工具函数 ──

def find_dial_center(gray):
    """霍夫圆检测找表盘中心"""
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)
    h, w = gray.shape
    for dp, p1, p2, minR, maxR in [
        (1.2, 50, 30, max(w,h)//4, max(w,h)//2+20),
        (1.5, 40, 25, 30, max(w,h)),
    ]:
        circles = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT, dp=dp,
            minDist=100, param1=p1, param2=p2, minRadius=minR, maxRadius=maxR)
        if circles is not None:
            c = np.round(circles[0][0]).astype(int)
            return (c[0], c[1]), c[2]
    return (w // 2, h // 2), min(w, h) // 2


def detect_pointer_angle_hough(img, center):
    """
    基于霍夫变换 + 中心约束的指针检测
    找经过中心附近的、最长的直线
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if len(img.shape)==3 else img.copy()
    blurred = cv2.GaussianBlur(gray, (5,5), 1.0)
    edges = cv2.Canny(blurred, 30, 100)

    cx, cy = center
    scan_r = int(min(h,w)*0.45)

    # 霍夫直线检测
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=30,
                            minLineLength=scan_r//3, maxLineGap=8)

    best_line = None
    best_score = -1e9

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            length = np.sqrt((x2-x1)**2 + (y2-y1)**2)
            if length < 10:
                continue
            # 线中点
            mx, my = (x1+x2)/2, (y1+y2)/2
            # 到中心的距离
            d_center = np.sqrt((mx-cx)**2 + (my-cy)**2)
            # 线的方向角
            a = math.degrees(math.atan2(-(y2-y1), x2-x1)) % 360
            # 评分：长 + 经过中心附近
            score = length - d_center * 0.5
            if score > best_score:
                best_score = score
                best_line = (x1, y1, x2, y2, a, length, d_center)

    if best_line is not None:
        x1, y1, x2, y2 = best_line[:4]
        angle = best_line[4]
        # 确定尖端（离中心远的一端）
        d1 = np.sqrt((x1-cx)**2 + (y1-cy)**2)
        d2 = np.sqrt((x2-cx)**2 + (y2-cy)**2)
        tip = (x2, y2) if d2 > d1 else (x1, y1)
        return angle, tip, best_line

    # 备选：径向扫描
    return detect_pointer_angle_radial(img, center)


def detect_pointer_angle_radial(img, center):
    """径向扫描法（备选）"""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if len(img.shape)==3 else img.copy()
    blurred = cv2.GaussianBlur(gray, (5,5), 1.0)
    edges = cv2.Canny(blurred, 20, 80)
    inv = 255 - blurred
    cx, cy = center
    sr = int(min(h,w)*0.4)

    resp = []
    for deg in range(360):
        ar = math.radians(deg)
        dx, dy = math.cos(ar), -math.sin(ar)
        total, n = 0, 0
        for r in range(int(sr*0.05), sr, 2):
            px, py = int(cx+dx*r), int(cy+dy*r)
            if 0<=px<w and 0<=py<h:
                total += (inv[py,px]/255*0.6 + edges[py,px]/255*0.4)*min(1.0,r/40)
                n += 1
        resp.append(total/max(n,1))

    smoothed = uniform_filter1d(np.array(resp), size=5)
    angle = int(np.argmax(smoothed))
    tip = (int(cx+math.cos(math.radians(angle))*sr),
           int(cy-math.sin(math.radians(angle))*sr))
    return angle, tip, None


def ocr_and_filter(img, center):
    """OCR识别并过滤，只保留置信度高的刻度数字"""
    results = ocr.readtext(img)
    digits = []
    units_found = set()

    for bbox, text, conf in results:
        pts = np.array(bbox)
        cx = pts[:,0].mean()
        cy = pts[:,1].mean()

        # 检测单位
        text_upper = text.strip().upper()
        if text_upper in ['MPa', 'KPA', 'BAR', 'PSI', 'KG/CM²', 'KGF/CM²', 'PA']:
            units_found.add(text_upper)
            continue
        if any(u in text_upper for u in ['MPA', 'KPA', 'BAR']):
            units_found.add(text_upper)
            continue

        # 检测数字
        tc = text.strip().replace('.', '').replace('-', '')
        if tc.isdigit() and conf > 0.5:
            num = float(text.strip())
            a = math.degrees(math.atan2(-(cy-center[1]), cx-center[0])) % 360
            digits.append((num, a, conf, float(cx), float(cy)))

    digits.sort(key=lambda x: x[1])
    return digits, list(units_found)


def infer_range_and_unit(digits):
    """根据刻度数字推断量程和单位"""
    if len(digits) >= 2:
        values = [d[0] for d in digits]
        max_val = max(values)
        if max_val <= 1: return "0-1", "MPa"
        if max_val <= 1.6: return "0-1.6", "MPa"
        if max_val <= 2.5: return "0-2.5", "MPa"
        if max_val <= 10: return "0-10", "MPa" if max_val > 5 else "0-10", "bar"
        if max_val <= 25: return "0-25", "bar"
        if max_val <= 40: return "0-40", "MPa"
        if max_val <= 60: return "0-60", "bar"
    return "", ""


def compute_reading(angle, digits):
    """线性插值读数"""
    if len(digits) < 2:
        return None

    # 按角度排序
    sd = sorted(digits, key=lambda x: x[1])

    # 环绕处理
    a = angle
    if a < sd[0][1]:
        a += 360
    if a > sd[-1][1] + 10:
        a -= 360

    for i in range(len(sd)-1):
        a1, v1 = sd[i][1], sd[i][0]
        a2, v2 = sd[i+1][1], sd[i+1][0]
        if a1 <= a <= a2:
            r = (a-a1)/(a2-a1) if a2 != a1 else 0
            return v1 + r*(v2-v1)
    return None


# ── 主处理函数 ──

def process_image(upload):
    if upload is None:
        return None, "请上传一张图片", None

    img_rgb = np.array(Image.open(upload).convert("RGB"))
    h0, w0 = img_rgb.shape[:2]
    t0 = time.time()

    # YOLO 检测
    dets = model(img_rgb, conf=0.25, device="cpu", verbose=False)[0]
    boxes = dets.boxes
    t1 = time.time()

    canvas = img_rgb.copy()
    report_lines = [f"⏱ 处理时间: {(time.time()-t0)*1000:.0f} ms", "─"*45]
    all_readings = []

    if len(boxes) == 0:
        center, radius = find_dial_center(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY))
        angle, tip, bl = detect_pointer_angle_hough(img_rgb, center)
        digits, units = ocr_and_filter(img_rgb, center)
        reading = compute_reading(angle, digits)
        rng, def_unit = infer_range_and_unit(digits)

        unit = units[0] if units else def_unit
        r_str = f"{reading:.2f} {unit}" if reading else "N/A"
        report_lines.append(f"📊 仪表（整图分析）")
        report_lines.append(f"   指针角度: {angle}°")
        report_lines.append(f"   刻度数字: {[int(d[0]) for d in digits]}")
        report_lines.append(f"   单位: {unit or 'unk'}")
        report_lines.append(f"   读数: {r_str}")

        cv2.circle(canvas, center, 6, (0,255,255), -1)
        cv2.line(canvas, center, tip, (255,0,0), 3)
        cv2.putText(canvas, r_str, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,200,0), 2)
        all_readings.append(r_str)
    else:
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = box.conf[0]
            pad = 15
            x1, y1 = max(0,x1-pad), max(0,y1-pad)
            x2, y2 = min(w0,x2+pad), min(h0,y2+pad)
            crop = img_rgb[y1:y2, x1:x2]

            cv2.rectangle(canvas, (x1,y1), (x2,y2), (0,255,0), 2)

            center, _ = find_dial_center(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY))
            angle, tip, bl = detect_pointer_angle_hough(crop, center)
            digits, units = ocr_and_filter(crop, center)
            reading = compute_reading(angle, digits)
            rng, def_unit = infer_range_and_unit(digits)

            unit = units[0] if units else def_unit
            r_str = f"{reading:.2f} {unit}" if reading else "N/A"

            abs_c = (center[0]+x1, center[1]+y1)
            abs_t = (tip[0]+x1, tip[1]+y1)
            cv2.circle(canvas, abs_c, 5, (0,255,255), -1)
            cv2.line(canvas, abs_c, abs_t, (255,0,0), 3)
            cv2.putText(canvas, r_str, (x1,y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,200,0), 2)

            report_lines.append(f"📊 仪表{i+1} (conf={conf:.2f})")
            report_lines.append(f"   指针角度: {angle}°")
            report_lines.append(f"   刻度数字: {[int(d[0]) for d in digits]}")
            report_lines.append(f"   单位: {unit or 'unk'}")
            report_lines.append(f"   读数: {r_str}")
            all_readings.append(r_str)

    report_lines.append(f"─"*45)
    report_lines.append(f"✅ 检测到 {max(len(boxes),1)} 个仪表")

    return canvas, "\n".join(report_lines), upload


# ── Gradio 界面 ──

demo = gr.Interface(
    fn=process_image,
    inputs=gr.Image(type="filepath", label="上传仪表图片"),
    outputs=[
        gr.Image(type="numpy", label="检测结果"),
        gr.Textbox(label="分析报告", lines=16),
        gr.Image(type="filepath", label="原图"),
    ],
    title="工业仪表检测与读数 Demo v2",
    description="""
上传工业仪表照片，自动完成：**YOLO检测 → 指针识别 → OCR刻度数字 → 读数**

注意：读数精度受指针检测和OCR识别共同影响。
""",
    examples=[
        ["datasets/meter_seg/images/train/456.jpg"],
        ["datasets/meter_seg/images/train/630.jpg"],
        ["datasets/meter_seg/images/train/693.jpg"],
        ["datasets/yolo_meter_det/val/images/20190822_105.jpg"],
    ],
)

if __name__ == "__main__":
    print("="*50)
    print("Web UI v2 启动: http://127.0.0.1:7861")
    print("="*50)
    demo.launch(server_name="0.0.0.0", server_port=7861)
