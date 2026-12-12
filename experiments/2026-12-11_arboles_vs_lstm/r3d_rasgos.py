"""Rasgos R3D-18 (Kinetics-400, congelada) sobre recorte 224x224 centrado en la rata (centroide DLC), reescalado a 112.
Un vector de 512 cada 4 fotogramas, calculado con los 16 fotogramas centrados. Salida: cnn3d/<id>.npy float16 (ceil(n/4), 512)."""
import os,sys,glob,re,unicodedata,numpy as np,pandas as pd,cv2,torch,torchvision
dev='cuda'; B='/home/m/Dropbox/Projects/CIN-2/'; O=os.path.dirname(os.path.abspath(__file__))+'/cnn3d/'; os.makedirs(O,exist_ok=True)
def cl(n): n=re.sub(r"dlc.*","",unicodedata.normalize('NFC',n.lower())); return n.replace(" ","").replace("-","").replace("_","").replace("ó","")
m=torchvision.models.video.r3d_18(weights=torchvision.models.video.R3D_18_Weights.KINETICS400_V1); m.fc=torch.nn.Identity(); m=m.eval().to(dev).half()
mu=torch.tensor([.43216,.394666,.37645],device=dev).view(1,3,1,1,1); sd=torch.tensor([.22803,.22145,.216989],device=dev).view(1,3,1,1,1)
R=112; ST=4; L=16
for f in sorted(glob.glob(B+'videos/*_filtered.csv')):
    k=cl(os.path.basename(f)); mp4=f.split('DLC_')[0]+'.mp4'
    if os.path.exists(O+k+'.npy') or not os.path.exists(mp4): continue
    d=pd.read_csv(f,header=[0,1,2]); g_=lambda c:pd.Series(np.nanmedian(d.xs(c,axis=1,level=2).apply(pd.to_numeric,errors='coerce').values,1)).interpolate().bfill().ffill().rolling(15,center=True,min_periods=1).median().values
    cx,cy=g_('x'),g_('y'); cap=cv2.VideoCapture(mp4); F=[]
    while len(F)<len(cx):
        ok,fr=cap.read()
        if not ok: break
        fr=cv2.copyMakeBorder(cv2.cvtColor(fr,cv2.COLOR_BGR2RGB),R,R,R,R,cv2.BORDER_CONSTANT,0); i=len(F); x0,y0=int(cx[i]),int(cy[i])
        F.append(cv2.resize(fr[y0:y0+2*R,x0:x0+2*R],(112,112),interpolation=cv2.INTER_AREA))
    F=np.stack(F); n=len(F); cen=np.arange(0,n,ST); out=[]
    with torch.no_grad():
        for b in range(0,len(cen),64):
            idx=np.clip(cen[b:b+64,None]+np.arange(-L//2,L//2)[None],0,n-1)        # (B,16)
            x=torch.from_numpy(F[idx]).to(dev).permute(0,4,1,2,3).float()/255      # (B,3,16,112,112)
            out.append(m(((x-mu)/sd).half()).float().cpu().numpy().astype(np.float16))
    out=np.vstack(out); np.save(O+k+'.npy',out); print(k,n,out.shape,flush=True)
