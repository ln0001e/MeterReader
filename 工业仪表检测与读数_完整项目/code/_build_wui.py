import sys
with open('webui_final.py','r',encoding='latin-1') as f:
    c=f.read()

# 1. OCR loop: add raw text + decimal fix
old_ocr = '        c=text.strip().replace(".","").replace("-","")\n        if not c.isdigit() or conf<0.3: continue\n        n=float(text.strip())\n        if n!=round(n) and (n<0.3 or n>10): continue\n        if n>100 or n<=0: continue\n        pts=np.array(bbox)\n        a=math.degrees(math.atan2(-(pts[:,1].mean()-ct[1]),pts[:,0].mean()-ct[0]))%360\n        dig.append((n,a))'

new_ocr = '        raw=text.strip()\n        c=raw.replace(".","").replace("-","")\n        if not c.isdigit() or conf<0.3: continue\n        n=float(raw)\n        if n!=round(n) and (n<0.3 or n>10): continue\n        if n>100 or n<=0: continue\n        pts=np.array(bbox)\n        a=math.degrees(math.atan2(-(pts[:,1].mean()-ct[1]),pts[:,0].mean()-ct[0]))%360\n        dig.append((n,a,raw))\n    # Fix OCR decimal loss: "04" -> 0.4 (per-digit, not all)\n    dig=[(d[0]/10,d[1],d[2]) if d[2].startswith("0") and "." not in d[2] and len(d[2])>=2 else (d[0],d[1],d[2]) for d in dig]'

c=c.replace(old_ocr, new_ocr)

# 2. Unit: safe logic
old_unit = '    if not unit:\n        mv=max([d[0] for d in dig]) if dig else 0\n        unit="MPa" if mv<=2.5 else "bar"'
new_unit = '    if unit:\n        u=unit.upper()\n        if u=="PA": unit="KPA"\n        elif u=="KPA": unit="KPA"\n        elif u=="MPA": unit="MPa"\n        elif u=="BAR": unit="bar"\n        elif u=="PSI": unit="PSI"\n    if not unit:\n        unit="?"'
c=c.replace(old_unit, new_unit)

# 3. Scale resolution init
c=c.replace('    # Remove outliers:', '    scale_resolution=""; n_intervals=0\n    # Remove outliers:')

# 4. Return
c=c.replace('return angle,ct,tip,rs,ds,unit,za,pfz', 'return angle,ct,tip,rs,ds,unit,za,pfz,scale_resolution,n_intervals')

# 5. Callers
c=c.replace('angle,ct,tip,rs,ds,unit,za,pfz=analyze(img,fname)', 'angle,ct,tip,rs,ds,unit,za,pfz,res,n_intv=analyze(img,fname)')
c=c.replace('angle,ct,tip,rs,ds,unit,za,pfz=analyze(crop,"")', 'angle,ct,tip,rs,ds,unit,za,pfz,res,n_intv=analyze(crop,"")')

# 6. Scale report
c=c.replace('lines.append("  reading: %s"%(rs))', 'lines.append("  scale: div=%s, %d intv"%(res,n_intv))\n        lines.append("  reading: %s"%(rs))')

# 7. Unit dropdown
c=c.replace('inputs=gr.Image(type="filepath",label="Upload"),', 'inputs=[gr.Image(type="filepath",label="Upload"),\n                gr.Dropdown(choices=["Auto","bar","MPa","KPA","PSI"], value="Auto", label="Unit")],')

# 8. Examples
old_ex = 'for f in ["149.jpg","86.jpg","397.jpg","619.jpg","605.jpg","79.jpg"]: exs.append(os.path.join(sd,f))'
new_ex = 'for f in ["263.jpg","15.jpg","288.jpg","392.jpg","633.jpg","729.jpg"]: exs.append([os.path.join(sd,f),"Auto"])'
c=c.replace(old_ex, new_ex)

# 9. run() signature
c=c.replace('def run(upload):', 'def run(upload, unit_override):')

# 10. apply_unit logic after upload check
old_run = '    if upload is None: return None,"Upload image"\n    img=np.array(Image.open(upload).convert("RGB"))\n    fname=os.path.basename(upload) if upload else ""\n    h0,w0=img.shape[:2]; t0=time.time()\n    _ensure_models()\n    boxes=YOLO_MODEL(img,conf=0.25,device="cpu",verbose=False)[0].boxes\n    can=img.copy(); lines=[]; n_box=len(boxes) if boxes else 0\n    if n_box==0:\n        angle,ct,tip,rs,ds,unit,za,pfz,res,n_intv=analyze(img,fname)'
new_run = '    if upload is None: return None,"Upload image"\n    img=np.array(Image.open(upload).convert("RGB"))\n    fname=os.path.basename(upload) if upload else ""\n    h0,w0=img.shape[:2]; t0=time.time()\n    _ensure_models()\n    boxes=YOLO_MODEL(img,conf=0.25,device="cpu",verbose=False)[0].boxes\n    can=img.copy(); lines=[]; n_box=len(boxes) if boxes else 0\n    def apply_unit(rs,unit):\n        if unit_override!="Auto":\n            unit=unit_override\n            if rs!="N/A":\n                base=rs.split()[0] if " " in rs else rs\n                rs="%s %s"%(base,unit)\n        return rs,unit\n    if n_box==0:\n        angle,ct,tip,rs,ds,unit,za,pfz,res,n_intv=analyze(img,fname)\n        rs,unit=apply_unit(rs,unit)'
c=c.replace(old_run, new_run)

# 11. apply_unit for multi-box
c=c.replace('angle,ct,tip,rs,ds,unit,za,pfz,res,n_intv=analyze(crop,"")\n', 'angle,ct,tip,rs,ds,unit,za,pfz,res,n_intv=analyze(crop,"")\n            rs,unit=apply_unit(rs,unit)\n')

# 12. Port
c=c.replace('server_port=7872', 'server_port=7876')

with open('wui_new.py','w',encoding='latin-1') as f:
    f.write(c)
compile(c, 'wui_new.py', 'exec')
print('OK')
