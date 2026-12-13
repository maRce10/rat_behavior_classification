"""Ronda 10: rasgos de DINOv2 ViT-B/14 (autosupervisada, congelada; token CLS + media de los parches) por fotograma sobre un recorte 224x224 centrado en la rata (centroide DLC).
Dos corrientes: apariencia (fotograma gris x3) y movimiento (|f(t)-f(t-2)|, |f(t+2)-f(t)|, |f(t+2)-f(t-2)|, realzado x4).
Salida: dino/<id>.npy float16 (frames, 2*1536). Uso: python dino_rasgos.py [cpu|cuda] [max_frames]"""
import os,sys,glob,re,unicodedata,numpy as np,pandas as pd,cv2,torch,torchvision
dev=sys.argv[1] if len(sys.argv)>1 else 'cuda'; MAXF=int(sys.argv[2]) if len(sys.argv)>2 else 10**9
B='/home/m/Dropbox/Projects/CIN-2/'; O=os.path.dirname(os.path.abspath(__file__))+'/dino/'; os.makedirs(O,exist_ok=True)
def cl(n): n=re.sub(r"dlc.*","",unicodedata.normalize('NFC',n.lower())); return n.replace(" ","").replace("-","").replace("_","").replace("ó","")
m=torch.hub.load('facebookresearch/dinov2','dinov2_vitb14')
m=m.eval().to(dev); half=dev=='cuda'; m=m.half() if half else m
mu=torch.tensor([.485,.456,.406],device=dev).view(1,3,1,1); sd=torch.tensor([.229,.224,.225],device=dev).view(1,3,1,1)
@torch.no_grad()
def emb(x):  # x uint8 (n,224,224,3)
    t=torch.from_numpy(x).to(dev).permute(0,3,1,2).float()/255; t=(t-mu)/sd; t=t.half() if half else t
    o=m.forward_features(t); z=torch.cat([o['x_norm_clstoken'],o['x_norm_patchtokens'].mean(1)],1)
    return z.float().cpu().numpy().astype(np.float16)
R=112
for f in sorted(glob.glob(B+'videos/*_filtered.csv')+glob.glob(B+'videos_recuperados/*_filtered.csv')):
    k=cl(os.path.basename(f)); mp4=f.split('DLC_')[0]+'.mp4'
    if os.path.exists(O+k+'.npy') or not os.path.exists(mp4): continue
    d=pd.read_csv(f,header=[0,1,2]); cx=np.nanmedian(d.xs('x',axis=1,level=2).apply(pd.to_numeric,errors='coerce').values,1); cy=np.nanmedian(d.xs('y',axis=1,level=2).apply(pd.to_numeric,errors='coerce').values,1)
    cx=pd.Series(cx).interpolate().bfill().ffill().rolling(15,center=True,min_periods=1).median().values; cy=pd.Series(cy).interpolate().bfill().ffill().rolling(15,center=True,min_periods=1).median().values
    cap=cv2.VideoCapture(mp4); G=[]
    while len(G)<min(len(cx),MAXF):
        ok,fr=cap.read()
        if not ok: break
        g=cv2.copyMakeBorder(cv2.cvtColor(fr,cv2.COLOR_BGR2GRAY),R,R,R,R,cv2.BORDER_CONSTANT,0); i=len(G); x0,y0=int(cx[i]),int(cy[i]); G.append(g[y0:y0+2*R,x0:x0+2*R])
    G=np.stack(G); n=len(G); a=np.repeat(G[...,None],3,3)
    p=lambda s:G[np.clip(np.arange(n)+s,0,n-1)].astype(np.int16)
    mv=np.clip(np.stack([abs(p(0)-p(-2)),abs(p(2)-p(0)),abs(p(2)-p(-2))],3)*4,0,255).astype(np.uint8)
    out=np.concatenate([np.vstack([emb(z[i:i+128]) for i in range(0,n,128)]) for z in (a,mv)],1)
    np.save(O+k+'.npy',out); print(k,out.shape,flush=True)
    if MAXF<10**9: break
