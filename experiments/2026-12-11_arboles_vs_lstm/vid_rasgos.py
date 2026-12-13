"""Ronda 13: rasgos de redes de video autosupervisadas, congeladas, sobre el recorte 224x224 centrado en la rata (centroide DLC).
  python vid_rasgos.py videomae -> vmae/<id>.npy  : VideoMAE ViT-B (MCG-NJU/videomae-base, preentrenada sin etiquetas en Kinetics), 768
  python vid_rasgos.py vjepa2   -> vjepa/<id>.npy : V-JEPA 2 ViT-L (facebook/vjepa2-vitl-fpc64-256, sin etiquetas), 1024
Un vector (media de los tokens de la última capa) cada 4 fotogramas, con los 16 fotogramas centrados (como R3D-18 en la ronda 6).
Salida float16 (ceil(n/4), D)."""
import os,sys,glob,re,unicodedata,numpy as np,pandas as pd,cv2,torch
V=sys.argv[1]; MAXF=int(sys.argv[2]) if len(sys.argv)>2 else 10**9; dev='cuda'
B='/home/m/Dropbox/Projects/CIN-2/'; O=os.path.dirname(os.path.abspath(__file__))+{'videomae':'/vmae/','vjepa2':'/vjepa/'}[V]; os.makedirs(O,exist_ok=True)
def cl(n): n=re.sub(r"dlc.*","",unicodedata.normalize('NFC',n.lower())); return n.replace(" ","").replace("-","").replace("_","").replace("ó","")
if V=='videomae':
    from transformers import VideoMAEModel; m=VideoMAEModel.from_pretrained('MCG-NJU/videomae-base',torch_dtype=torch.float16)
    mu,sd=[.485,.456,.406],[.229,.224,.225]
    def feats(x): return m(pixel_values=x).last_hidden_state.mean(1)          # x (B,T,3,H,W)
else:
    from transformers import AutoModel; m=AutoModel.from_pretrained('facebook/vjepa2-vitl-fpc64-256',torch_dtype=torch.float16)
    mu,sd=[.485,.456,.406],[.229,.224,.225]
    def feats(x): return m.get_vision_features(pixel_values_videos=x).mean(1) if hasattr(m,'get_vision_features') else m(pixel_values_videos=x,skip_predictor=True).last_hidden_state.mean(1)
m=m.eval().to(dev); mu=torch.tensor(mu,device=dev).view(1,1,3,1,1); sd=torch.tensor(sd,device=dev).view(1,1,3,1,1)
R=112; ST=4; L=16; BS=16
for f in sorted(glob.glob(B+'videos/*_filtered.csv')+glob.glob(B+'videos_recuperados/*_filtered.csv')):
    k=cl(os.path.basename(f)); mp4=f.split('DLC_')[0]+'.mp4'
    if os.path.exists(O+k+'.npy') or not os.path.exists(mp4): continue
    d=pd.read_csv(f,header=[0,1,2]); g_=lambda c:pd.Series(np.nanmedian(d.xs(c,axis=1,level=2).apply(pd.to_numeric,errors='coerce').values,1)).interpolate().bfill().ffill().rolling(15,center=True,min_periods=1).median().values
    cx,cy=g_('x'),g_('y'); cap=cv2.VideoCapture(mp4); F=[]
    while len(F)<min(len(cx),MAXF):
        ok,fr=cap.read()
        if not ok: break
        fr=cv2.copyMakeBorder(cv2.cvtColor(fr,cv2.COLOR_BGR2RGB),R,R,R,R,cv2.BORDER_CONSTANT,0); i=len(F); x0,y0=int(cx[i]),int(cy[i])
        F.append(fr[y0:y0+2*R,x0:x0+2*R])
    F=np.stack(F); n=len(F); cen=np.arange(0,n,ST); out=[]
    with torch.no_grad():
        for b in range(0,len(cen),BS):
            idx=np.clip(cen[b:b+BS,None]+np.arange(-L//2,L//2)[None],0,n-1)
            x=torch.from_numpy(F[idx]).to(dev).permute(0,1,4,2,3).float()/255         # (B,16,3,224,224)
            out.append(feats(((x-mu)/sd).half()).float().cpu().numpy().astype(np.float16))
    out=np.vstack(out); np.save(O+k+'.npy',out); print(k,n,out.shape,np.isfinite(out.astype('f4')).all(),flush=True)
    if MAXF<10**9: break
