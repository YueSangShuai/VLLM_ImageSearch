import onnxruntime as ort, cv2, numpy as np, glob, os, statistics

WV = {  # WeVisOne 板端输出（0-1000 归一化）
"0bb57776":(365,160,1000,930),"159179d1":(65,175,1000,1000),"323e43cc":(721,437,1000,888),
"40b321cc":(65,90,1000,981),"6368be9f":(185,115,1000,1000),"687208fd":(313,75,1000,975),
"6d382768":(103,397,1000,994),"7022ad29":(185,75,1000,1000),"7ac68fbe":(2,3,1000,996),
"807d5c17":(313,115,1000,997),"88f8cabd":(33,67,1000,1000),"8dd07457":(133,160,1000,904),
"916abae1":(103,0,888,949),"93d6dc94":(0,5,1000,990),"a5124cb4":(313,160,1000,888),
"a657ad64":(0,176,1000,995),"ae52d3b6":(744,557,1000,888),"cce4ba2c":(125,153,1000,1000),
"cf597d5c":(313,235,1000,990),"df6df576":(5,93,1000,1000)}

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sess = ort.InferenceSession("/data/yuesang/LLM/FG-CLIP/models/onnx/yolov8n-640.onnx",
                            providers=["CPUExecutionProvider"])
iname = sess.get_inputs()[0].name

def iou(a,b):
    x1,y1=max(a[0],b[0]),max(a[1],b[1]); x2,y2=min(a[2],b[2]),min(a[3],b[3])
    inter=max(0,x2-x1)*max(0,y2-y1)
    ua=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/ua if ua>0 else 0.0

def yolo_persons(img):
    h0,w0 = img.shape[:2]
    s = cv2.resize(img,(640,640)).astype(np.float32)/255.0
    out = sess.run(None,{iname:s.transpose(2,0,1)[None]})[0][0]   # [84,8400]
    sc = out[4]; keep = np.where(sc>0.35)[0]
    order = keep[np.argsort(-sc[keep])]
    picked=[]
    for i in order:
        cx,cy,bw,bh = out[:4,i]
        b = [(cx-bw/2)/640*w0,(cy-bh/2)/640*h0,(cx+bw/2)/640*w0,(cy+bh/2)/640*h0]
        if all(iou(b,pb)<0.5 for pb,_ in picked): picked.append((b,sc[i]))
    return picked

rows=[]
for p,(wx1,wy1,wx2,wy2) in WV.items():
    f = glob.glob(f"{p}_*.jpg")[0]
    img = cv2.imread(f); h0,w0 = img.shape[:2]
    picked = yolo_persons(img)
    wb = (wx1/1000*w0, wy1/1000*h0, wx2/1000*w0, wy2/1000*h0)
    best = max(picked, key=lambda t: iou(wb,t[0])) if picked else None
    bi = iou(wb,best[0]) if best else 0.0
    rows.append((p,len(picked),[f"{t[0][0]:.0f},{t[0][1]:.0f},{t[0][2]:.0f},{t[0][3]:.0f}" for t in picked[:3]],round(bi,3)))
    dv = img.copy()
    for b,_ in picked: cv2.rectangle(dv,tuple(map(int,b[:2])),tuple(map(int,b[2:])),(0,255,0),2)
    cv2.rectangle(dv,tuple(map(int,wb[:2])),tuple(map(int,wb[2:])),(0,0,255),2)
    cv2.imwrite(f"/tmp/wevisone_ab_boxed/cmp_{p}.jpg", cv2.resize(dv,(448,448)))

print(f"{'img':10} {'yolo人数':>4}  yolo框(px)                                与WeVisOne最大IoU")
for r in rows: print(f"{r[0]} {r[1]:>6}  {','.join(r[2]):42} {r[3]}")
ious=[r[3] for r in rows]
print(f"\nmean IoU={statistics.mean(ious):.3f}  median={statistics.median(ious):.3f}  >=0.5: {sum(i>=0.5 for i in ious)}/20")
