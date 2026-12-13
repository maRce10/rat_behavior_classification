"""Ronda 11: rasgos de imagen por fotograma con otra red o con el recorte rotado.
  python img_rasgos.py dinov3      -> dino3/<id>.npy : DINOv3 ViT-B/16 (timm, congelada), recorte 224 sin rotar
  python img_rasgos.py dinov2_l    -> dino_l/<id>.npy : DINOv2 ViT-L/14 (ronda 12), recorte 224 sin rotar; float16 (frames, 2*2048)
  python img_rasgos.py dinov2_rot  -> dino_rot/<id>.npy : DINOv2 ViT-B/14, recorte 224 rotado para que el eje cola->lomo apunte arriba
Rasgos: token CLS + media de los parches, para apariencia (gris x3) y movimiento (|f(t)-f(t-2)|, |f(t+2)-f(t)|, |f(t+2)-f(t-2)|, x4),
igual que dino_rasgos.py. float16 (frames, 2*1536). Eje del cuerpo: Tail_base -> Spine_1 (DLC), suavizado con mediana móvil de 15."""
import os,sys,glob,re,unicodedata,numpy as np,pandas as pd,cv2,torch
V=sys.argv[1]; MAXF=int(sys.argv[2]) if len(sys.argv)>2 else 10**9; dev='cuda'
B='/home/m/Dropbox/Projects/CIN-2/'; O=os.path.dirname(os.path.abspath(__file__))+{'dinov3':'/dino3/','dinov2_rot':'/dino_rot/','dinov2_l':'/dino_l/'}[V]; os.makedirs(O,exist_ok=True)
def cl(n): n=re.sub(r"dlc.*","",unicodedata.normalize('NFC',n.lower())); return n.replace(" ","").replace("-","").replace("_","").replace("ó","")
if V=='dinov3':
    import timm; m=timm.create_model('vit_base_patch16_dinov3.lvd1689m',pretrained=True,num_classes=0); NP=m.num_prefix_tokens
    def feats(t): o=m.forward_features(t); return torch.cat([o[:,0],o[:,NP:].mean(1)],1)
else:
    m=torch.hub.load('facebookresearch/dinov2','dinov2_vitl14' if V=='dinov2_l' else 'dinov2_vitb14')
    def feats(t): o=m.forward_features(t); return torch.cat([o['x_norm_clstoken'],o['x_norm_patchtokens'].mean(1)],1)
m=m.eval().to(dev).half(); ROT=V.endswith('_rot')
mu=torch.tensor([.485,.456,.406],device=dev).view(1,3,1,1); sd=torch.tensor([.229,.224,.225],device=dev).view(1,3,1,1)
@torch.no_grad()
def emb(x):
    t=torch.from_numpy(x).to(dev).permute(0,3,1,2).float()/255; t=((t-mu)/sd).half()
    return feats(t).float().cpu().numpy().astype(np.float16)
sm=lambda a:pd.Series(a).interpolate().bfill().ffill().rolling(15,center=True,min_periods=1).median().values
R=112
for f in sorted(glob.glob(B+'videos/*_filtered.csv')+glob.glob(B+'videos_recuperados/*_filtered.csv')):
    k=cl(os.path.basename(f)); mp4=f.split('DLC_')[0]+'.mp4'
    if os.path.exists(O+k+'.npy') or not os.path.exists(mp4): continue
    d=pd.read_csv(f,header=[0,1,2]); X=d.xs('x',axis=1,level=2).apply(pd.to_numeric,errors='coerce').droplevel(0,axis=1); Y=d.xs('y',axis=1,level=2).apply(pd.to_numeric,errors='coerce').droplevel(0,axis=1)
    cx=sm(np.nanmedian(X.values,1)); cy=sm(np.nanmedian(Y.values,1))
    if ROT:
        L=d.xs('likelihood',axis=1,level=2).apply(pd.to_numeric,errors='coerce').droplevel(0,axis=1); bp=lambda p,c:np.where(L[p].values.ravel()>.6,c[p].values.ravel(),np.nan)
        vx=bp('Spine_1',X)-bp('Tail_base',X); vy=bp('Spine_1',Y)-bp('Tail_base',Y); n_=np.hypot(vx,vy)
        cs=sm(vx/n_); sn=sm(vy/n_); cs=np.nan_to_num(cs,nan=0.); sn=np.nan_to_num(sn,nan=-1.)
        ang=np.degrees(np.arctan2(sn,cs))+90   # rotación que lleva el eje a apuntar hacia arriba (0,-1)
    cap=cv2.VideoCapture(mp4); G=[]
    while len(G)<min(len(cx),MAXF):
        ok,fr=cap.read()
        if not ok: break
        g=cv2.cvtColor(fr,cv2.COLOR_BGR2GRAY); i=len(G)
        M=cv2.getRotationMatrix2D((float(cx[i]),float(cy[i])),float(ang[i]) if ROT else 0.,1.); M[:,2]+=[R-cx[i],R-cy[i]]
        G.append(cv2.warpAffine(g,M,(2*R,2*R),flags=cv2.INTER_LINEAR,borderValue=0))
        if ROT and i==100:   # control: el eje rotado debe apuntar hacia arriba
            p=lambda q:M@np.r_[q,1]; t=p([bp('Tail_base',X)[i],bp('Tail_base',Y)[i]]); s_=p([bp('Spine_1',X)[i],bp('Spine_1',Y)[i]])
            if np.isfinite(t).all() and np.isfinite(s_).all(): print('control eje (dx,dy):',np.round(s_-t,1),flush=True)
    G=np.stack(G); n=len(G); a=np.repeat(G[...,None],3,3)
    p=lambda s:G[np.clip(np.arange(n)+s,0,n-1)].astype(np.int16)
    mv=np.clip(np.stack([abs(p(0)-p(-2)),abs(p(2)-p(0)),abs(p(2)-p(-2))],3)*4,0,255).astype(np.uint8)
    out=np.concatenate([np.vstack([emb(z[i:i+128]) for i in range(0,n,128)]) for z in (a,mv)],1)
    np.save(O+k+'.npy',out); print(k,out.shape,flush=True)
    if MAXF<10**9:
        cv2.imwrite(os.path.dirname(O[:-1])+f'/control_{V}.png',np.hstack([G[j] for j in range(0,n,max(1,n//6))][:6])); break
