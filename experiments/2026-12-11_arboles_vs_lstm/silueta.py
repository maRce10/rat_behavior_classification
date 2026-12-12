"""Silueta y movimiento de píxeles por fotograma, guiados por DLC (centroide). Salida: silueta/<id>.npy"""
import cv2,glob,os,re,sys,numpy as np,pandas as pd
from multiprocessing import Pool
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from common import B,cl
O=os.path.dirname(os.path.abspath(__file__))+'/silueta/'; os.makedirs(O,exist_ok=True)
def run(f):
    k=cl(os.path.basename(f)); mp4=f.split('DLC_')[0]+'.mp4'
    if os.path.exists(O+k+'.npy') or not os.path.exists(mp4): return
    d=pd.read_csv(f,header=[0,1,2]); xy=d.xs('x',axis=1,level=2).apply(pd.to_numeric,errors='coerce').values, d.xs('y',axis=1,level=2).apply(pd.to_numeric,errors='coerce').values
    cx,cy=np.nanmedian(xy[0],1),np.nanmedian(xy[1],1)
    cap=cv2.VideoCapture(mp4); prev=None; out=[]; i=0; R=110
    while True:
        ok,fr=cap.read()
        if not ok or i>=len(cx): break
        g=cv2.cvtColor(fr,cv2.COLOR_BGR2GRAY); H,W=g.shape
        x0,y0=int(np.clip(cx[i]-R,0,W-1)),int(np.clip(cy[i]-R,0,H-1)); c=g[y0:y0+2*R,x0:x0+2*R]
        _,m=cv2.threshold(cv2.GaussianBlur(c,(5,5),0),0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        n,lab,st,_=cv2.connectedComponentsWithStats(m); v=np.full(12,np.nan)
        if n>1:
            j=1+np.argmax(st[1:,4]); mk=(lab==j).astype(np.uint8); cs,_=cv2.findContours(mk,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); ct=max(cs,key=cv2.contourArea)
            a=st[j,4]; hull=cv2.contourArea(cv2.convexHull(ct)); per=cv2.arcLength(ct,True)
            (_, (w1,w2),_)=cv2.minAreaRect(ct); dt=cv2.distanceTransform(mk,cv2.DIST_L2,5)
            ma,mi=(cv2.fitEllipse(ct)[1] if len(ct)>=5 else (np.nan,np.nan))
            v[:9]=[a,a/max(hull,1),per**2/max(a,1),max(w1,w2),min(w1,w2),max(ma,mi),min(ma,mi),dt.max(),c[mk>0].mean()]
            # movimiento de pixeles dentro de la silueta (dilatada) respecto al fotograma anterior, mismo recorte absoluto
            if prev is not None:
                p=prev[y0:y0+2*R,x0:x0+2*R]
                if p.shape==c.shape:
                    dm=cv2.dilate(mk,np.ones((7,7),np.uint8))>0; df=cv2.absdiff(c,p).astype(np.float32)
                    v[9]=df[dm].mean(); v[10]=(df[dm]>12).mean(); hd=dt>0.5*dt.max(); v[11]=df[dm&~hd].mean()-df[hd].mean() if hd.any() else np.nan
        out.append(v); prev=g; i+=1
    np.save(O+k+'.npy',np.array(out,dtype=np.float32)); print(k,len(out),flush=True)
if __name__=='__main__':
    with Pool(16) as p: p.map(run,sorted(glob.glob(B+'videos/*_filtered.csv')+glob.glob(B+'videos_recuperados/*_filtered.csv')))
