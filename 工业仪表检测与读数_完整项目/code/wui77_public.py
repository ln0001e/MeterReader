import os,sys,math,time,json
import cv2,numpy as np
from PIL import Image
import gradio as gr

BASE=os.path.dirname(os.path.abspath(__file__))
W=os.path.join(BASE,"weights/best.pt")
YOLO_MODEL=None
OCR_ENGINE=None
CENTERS={}
cp=os.path.join(BASE,"dial_centers.json")
if os.path.exists(cp):
    j=json.load(open(cp))
    for k,v in j.items(): CENTERS[k]=(v["cx"],v["cy"])
print("Loaded %d centers" % len(CENTERS))

def _ensure_models():
    global YOLO_MODEL, OCR_ENGINE
    if YOLO_MODEL is None:
        print("Loading YOLO...")
        from ultralytics import YOLO
        YOLO_MODEL=YOLO(W)
    if OCR_ENGINE is None:
        print("Loading EasyOCR...")
        os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"
        import easyocr
        OCR_ENGINE=easyocr.Reader(["en"],gpu=False)

def get_center(gray,name=""):
    if name and name in CENTERS: return CENTERS[name]
    b=cv2.GaussianBlur(gray,(9,9),2); h,w=gray.shape
    for dp,p1,p2 in[(1.2,50,30),(1.5,40,25)]:
        c=cv2.HoughCircles(b,cv2.HOUGH_GRADIENT,dp=dp,minDist=100,param1=p1,param2=p2,minRadius=max(w,h)//4,maxRadius=max(w,h)//2+20)
        if c is not None: return (int(c[0][0][0]),int(c[0][0][1]))
    return (w//2,h//2)

def detect_pointer(img,center):
    h,w=img.shape[:2]; cx,cy=center
    gray=cv2.cvtColor(img,cv2.COLOR_RGB2GRAY)
    blur=cv2.GaussianBlur(gray,(5,5),1.0)
    edges=cv2.Canny(blur,20,80)
    inv=255-blur
    mr=int(min(h,w)*0.45)
    # Step 1: Radial scan for rough direction
    resp=[]
    for d in range(360):
        dx,dy=math.cos(math.radians(d)),-math.sin(math.radians(d))
        t,n=0,0
        for r in range(20,mr,2):
            px,py=int(cx+dx*r),int(cy+dy*r)
            if 0<=px<w and 0<=py<h:
                t+=inv[py,px]/255.0; n+=1
        resp.append(t/max(n,1))
    from scipy.ndimage import uniform_filter1d as uf
    rad_angle=int(np.argmax(uf(np.array(resp),size=7)))
    # Step 2: Hough refinement near center
    lines=cv2.HoughLinesP(edges,1,math.pi/180,15,20,8)
    best=None; best_diff=999
    if lines is not None:
        for l in lines:
            x1,y1,x2,y2=l[0];le=math.sqrt((x2-x1)**2+(y2-y1)**2)
            if le<20: continue
            if abs(x2-x1)>0.01:
                s=(y2-y1)/(x2-x1);it=y1-s*x1
                d=abs(s*cx-cy+it)/math.sqrt(s*s+1)
            else: d=abs(cx-x1)
            if d>int(min(h,w))*0.12: continue
            d1=math.sqrt((x1-cx)**2+(y1-cy)**2)
            d2=math.sqrt((x2-cx)**2+(y2-cy)**2)
            tx,ty=(x2,y2) if d2>d1 else (x1,y1)
            a=math.degrees(math.atan2(-(ty-cy),tx-cx))%360
            diff=min(abs(a-rad_angle),360-abs(a-rad_angle))
            if diff<best_diff and diff<30: best_diff=diff; best=(a,int(tx),int(ty))
    if best: return best[0],(best[1],best[2])
    tx=int(cx+math.cos(math.radians(rad_angle))*mr)
    ty=int(cy-math.sin(math.radians(rad_angle))*mr)
    return rad_angle,(tx,ty)

def _reading(ptr_a,digits):
    if len(digits)<2: return None
    ccw=sorted(digits,key=lambda x:x[1]); n=len(ccw)
    gaps=[(i,(ccw[(i+1)%n][1] if (i+1)%n!=0 else ccw[(i+1)%n][1]+360)-ccw[i][1]) for i in range(n)]
    bg=max(range(n),key=lambda i:gaps[i][1]); si=(bg+1)%n
    uw=[]
    for k in range(n):
        idx=(si+k)%n; v,a=ccw[idx]
        if k==0: uw.append((v,a))
        else:
            prev=uw[-1][1]
            while a<prev: a+=360
            uw.append((v,a))
    pa=ptr_a
    while pa<uw[0][1]: pa+=360
    while pa>uw[-1][1]+360: pa-=360
    for i in range(len(uw)-1):
        v1,a1=uw[i]; v2,a2=uw[i+1]
        if a1<=pa<=a2:
            r=(pa-a1)/(a2-a1) if a2!=a1 else 0
            return v1+r*(v2-v1)
    v_last,a_last=uw[-1]
    for i in range(len(uw)-2,-1,-1):
        if uw[i][0]!=v_last: v_prev,a_prev=uw[i]; break
    else: v_prev,a_prev=uw[-2]
    step_v=v_last-v_prev; step_a=a_last-a_prev
    if step_a>0:
        extra=pa-a_last if pa>a_last else uw[0][1]-pa
        if pa>a_last: return v_last+(step_v/step_a)*extra
        else: return uw[0][0]-(step_v/step_a)*extra
    return None

def analyze(img,name):
    _ensure_models()
    g=cv2.cvtColor(img,cv2.COLOR_RGB2GRAY)
    ct=get_center(g,name)
    angle,tip=detect_pointer(img,ct)
    ro=OCR_ENGINE.readtext(img)
    dig=[]; unit=""
    for bbox,text,conf in ro:
        tu=text.strip().upper()
        if tu in["MPA","KPA","BAR","PSI","PA"]: unit=tu;continue
        raw=text.strip()
        c=raw.replace(".","").replace("-","")
        if not c.isdigit() or conf<0.3: continue
        n=float(raw)
        if n!=round(n) and (n<0.3 or n>10): continue
        if n>100 or n<=0: continue
        pts=np.array(bbox)
        a=math.degrees(math.atan2(-(pts[:,1].mean()-ct[1]),pts[:,0].mean()-ct[0]))%360
        dig.append((n,a,raw))
    # Decimal fix + sibling fix (while still 3-tuples)
    fixed=[(d[0]/10,d[1],d[2]) if d[2].startswith("0") and "." not in d[2] and len(d[2])>=2 else (d[0],d[1],d[2]) for d in dig]
    if any(d[2].startswith("0") and "." not in d[2] and len(d[2])>=2 for d in fixed) and max([d[0] for d in fixed])>8:
        fixed=[(d[0]/10,d[1],d[2]) if d[0]>8 else (d[0],d[1],d[2]) for d in fixed]
    # Strip to 2-tuples for all downstream code
    dig=[(d[0],d[1]) for d in fixed]
    if unit:
        u=unit.upper()
        if u=="PA": unit="KPA"
        elif u=="KPA": unit="KPA"
        elif u=="MPA": unit="MPa"
        elif u=="BAR": unit="bar"
        elif u=="PSI": unit="PSI"
    if not unit:
        unit="?"
    scale_resolution=""; n_intervals=0
    if len(dig)>=4:
        sv=sorted([d[0] for d in dig])
        gaps=[sv[i+1]-sv[i] for i in range(len(sv)-1)]
        med_gap=np.median(gaps) if gaps else 1
        clean=[]
        for v,a in dig:
            others=[abs(v-d[0]) for d in dig if abs(d[0]-v)>0.001]
            if others and min(others)>med_gap*2.5: continue
            clean.append((v,a))
        dig=clean
    ds=" ".join(["%d@%.0f"%(d[0],d[1]) for d in dig])
    reading=_reading(angle,dig) if angle is not None else None
    rs="%.2f %s"%(reading,unit) if reading is not None else "N/A (%s)"%(unit)
    if dig and angle is not None and len(dig)>=2:
        ccw=sorted(dig,key=lambda x:x[1]); n=len(ccw)
        gaps=[(i,(ccw[(i+1)%n][1] if (i+1)%n!=0 else ccw[(i+1)%n][1]+360)-ccw[i][1]) for i in range(n)]
        bg=max(range(n),key=lambda i:gaps[i][1]); si=(bg+1)%n
        uw=[]
        for k in range(n):
            idx=(si+k)%n; v,a=ccw[idx]
            if k==0: uw.append((v,a))
            else:
                prev=uw[-1][1]
                while a<prev: a+=360
                uw.append((v,a))
        v_f,a_f=uw[0]
        if len(uw)>=2:
            v_s,a_s=uw[1]
            if v_s>v_f:
                step_a=a_s-a_f; step_v=v_s-v_f
                za=(a_f-(v_f/step_v)*step_a)%360 if step_v>0 else a_f
            else: za=a_f
        else: za=a_f
        pfz=(angle-za)%360
    else: za=0; pfz=None
    return angle,ct,tip,rs,ds,unit,za,pfz,scale_resolution,n_intervals

def run(upload, unit_override):
    if upload is None: return None,"Upload image"
    # Handle both string path and Gradio FileData dict (from examples)
    if isinstance(upload, dict):
        upload = upload.get("path", upload.get("url", ""))
    img=np.array(Image.open(upload).convert("RGB"))
    fname=os.path.basename(upload) if upload else ""
    h0,w0=img.shape[:2]; t0=time.time()
    _ensure_models()
    boxes=YOLO_MODEL(img,conf=0.25,device="cpu",verbose=False)[0].boxes
    can=img.copy(); lines=[]; n_box=len(boxes) if boxes else 0
    def apply_unit(rs,unit):
        if unit_override!="Auto":
            unit=unit_override
            if rs!="N/A":
                base=rs.split()[0] if " " in rs else rs
                rs="%s %s"%(base,unit)
        return rs,unit
    if n_box==0:
        angle,ct,tip,rs,ds,unit,za,pfz,res,n_intv=analyze(img,fname)
        rs,unit=apply_unit(rs,unit)
        if angle is not None:
            cv2.circle(can,ct,6,(0,255,255),-1)
            cv2.line(can,ct,tip,(255,0,0),3)
        cv2.putText(can,rs,(10,30),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,200,0),2)
        lines.append("Meter: %s deg from 0-scale"%(("%.0f"%pfz) if pfz is not None else "N/A"))
        lines.append("  0-scale direction: %.0f deg"%(za))
        lines.append("  digits: [%s] unit=%s"%(ds,unit))
        lines.append("  scale: div=%s, %d intv"%(res,n_intv))
        lines.append("  reading: %s"%(rs))
    else:
        for i,box in enumerate(boxes):
            x1,y1,x2,y2=map(int,box.xyxy[0]); cf=box.conf[0]
            crop=img[max(0,y1-10):min(h0,y2+10),max(0,x1-10):min(w0,x2+10)]
            cv2.rectangle(can,(x1,y1),(x2,y2),(0,255,0),2)
            angle,ct,tip,rs,ds,unit,za,pfz,res,n_intv=analyze(crop,"")
            rs,unit=apply_unit(rs,unit)
            if angle is not None and tip:
                ac=(ct[0]+max(0,x1-10),ct[1]+max(0,y1-10))
                at_=(tip[0]+max(0,x1-10),tip[1]+max(0,y1-10))
                cv2.circle(can,ac,5,(0,255,255),-1)
                cv2.line(can,ac,at_,(255,0,0),3)
            cv2.putText(can,rs,(x1,y1-10),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,200,0),2)
            lines.append("Meter %d (%.2f): %s deg from 0-scale, reading=%s"%(i+1,cf,("%.0f"%pfz) if pfz is not None else "N/A",rs))
    lines.insert(0,"Time: %.0f ms" % ((time.time()-t0)*1000))
    lines.insert(1,"Dials: %d" % max(n_box,1))
    return can,"\n".join(lines)



if __name__=='__main__':
    demo = gr.Interface(
        fn=run,
        inputs=[gr.Image(type="filepath",label="Upload"),
                gr.Dropdown(choices=["Auto","bar","MPa","KPA","PSI"], value="Auto", label="Unit")],
        outputs=[gr.Image(type="numpy",label="Result"),gr.Textbox(label="Report",lines=16)],
        title="Meter Reader",
    examples=[["imgs/263.jpg","Auto"],["imgs/15.jpg","Auto"],["imgs/288.jpg","Auto"],["imgs/392.jpg","Auto"],["imgs/633.jpg","Auto"],["imgs/729.jpg","Auto"]],
    )
    demo.launch(server_name="0.0.0.0",server_port=7879, share=True)
