"""Ronda 8, rasgos por fotograma: movimiento de píxeles y flujo óptico por zona del cuerpo (cabeza, tronco, cadera),
asignando cada píxel de la silueta al ancla DLC más cercana. Salida: zonas/<id>.npy (fotogramas x 16)."""
import cv2,glob,os,sys,numpy as np,pandas as pd
from multiprocessing import Pool
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from common import B,cl
O=os.path.dirname(os.path.abspath(__file__))+'/zonas/'; os.makedirs(O,exist_ok=True)
def run(f):
    k=cl(os.path.basename(f)); mp4=f.split('DLC_')[0]+'.mp4'
    if os.path.exists(O+k+'.npy') or not os.path.exists(mp4): return
    d=pd.read_csv(f,header=[0,1,2],index_col=0); d.columns=[f'{b}_{c}' for _,b,c in d.columns]; d=d.apply(pd.to_numeric,errors='coerce').interpolate().bfill().ffill()
    P=lambda b:d[[b+'_x',b+'_y']].values
    head=(P('Nose')+P('Left_ear')+P('Right_ear'))/3; mid=P('Center'); rear=(P('Spine_2')+P('Tail_base'))/2
    cap=cv2.VideoCapture(mp4); prev=None; out=[]; i=0; R=110; S=0.5
    while True:
        ok,fr=cap.read()
        if not ok or i>=len(d): break
        g=cv2.cvtColor(fr,cv2.COLOR_BGR2GRAY); H,W=g.shape; v=np.full(16,np.nan)
        x0,y0=int(np.clip(mid[i,0]-R,0,W-2*R)),int(np.clip(mid[i,1]-R,0,H-2*R)); c=g[y0:y0+2*R,x0:x0+2*R]
        if prev is not None and c.shape==(2*R,2*R):
            p=prev[y0:y0+2*R,x0:x0+2*R]
            _,m=cv2.threshold(cv2.GaussianBlur(c,(5,5),0),0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
            m=cv2.dilate(m,np.ones((7,7),np.uint8))>0
            yy,xx=np.mgrid[0:2*R,0:2*R]; A=np.stack([head[i],mid[i],rear[i]])-[x0,y0]
            dist=np.stack([(xx-a[0])**2+(yy-a[1])**2 for a in A]); z=dist.argmin(0)
            df=cv2.absdiff(c,p).astype(np.float32)
            cs,ps=cv2.resize(c,None,fx=S,fy=S),cv2.resize(p,None,fx=S,fy=S)
            fl=cv2.calcOpticalFlowFarneback(ps,cs,None,0.5,2,9,3,5,1.1,0); fl=cv2.resize(fl,(2*R,2*R))/S
            u=head[i]-rear[i]; u=u/(np.linalg.norm(u)+1e-6); wv=np.array([-u[1],u[0]])
            gm=fl[m].mean(0) if m.any() else np.zeros(2)          # traslación de toda la rata
            for j in range(3):
                mk=m&(z==j)
                if mk.sum()<20: continue
                f2=fl[mk]-gm; v[j]=df[mk].mean(); v[3+j]=(df[mk]>12).mean(); v[6+j]=np.linalg.norm(f2,axis=1).mean()
                if j==0: v[9]=np.abs(f2@u).mean(); v[10]=np.abs(f2@wv).mean(); v[11]=(fl[mk]@u).mean()
            v[12]=gm@u; v[13]=np.abs(gm@wv); v[14]=np.linalg.norm(gm); v[15]=np.linalg.norm(fl[m],axis=1).std() if m.any() else np.nan
        out.append(v); prev=g; i+=1
    np.save(O+k+'.npy',np.array(out,dtype=np.float32)); print(k,len(out),flush=True)
if __name__=='__main__':
    with Pool(16) as p: p.map(run,sorted(glob.glob(B+'videos/*_filtered.csv')+glob.glob(B+'videos_recuperados/*_filtered.csv')))
