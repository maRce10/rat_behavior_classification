import os,re,glob,sys
os.environ['CUDA_VISIBLE_DEVICES']='-1'; os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
import numpy as np,pandas as pd
from collections import Counter
from scipy.signal import savgol_filter
from scipy.ndimage import uniform_filter1d
B='/home/m/Dropbox/Projects/CIN-2/'; R='/home/m/Dropbox/Projects/automated_rat_behavior_classification/scripts/'
WINDOW_SIZE=45;STEP_SIZE=5;FPS=30
# usa las funciones de features EXACTAS de v06
src=open(R+'behavior_pipeline_v06.qmd',encoding='utf-8').read()
ch=re.findall(r"```\{python\}\n(.*?)```",src,re.S)
exec(next(c for c in ch if 'def extract_features' in c))
import unicodedata
def cl(n):
    n=unicodedata.normalize('NFC',n.lower()); n=re.sub(r"dlc.*","",n)
    return n.replace(" ","").replace("-","").replace("_","").replace("ó","")  # arregla la tilde de 'correción'
def ids(p): return {cl(l.strip()) for l in open(R+p,encoding='utf-8') if l.strip()}
TR,TE=ids('train_videos.txt'),ids('test_videos.txt')
CL=['Desplazamiento','Grooming','Inmovilidad','Rearing','Resting']
def frame_labels(p):
    try:x=pd.read_csv(p,sep=';')
    except UnicodeDecodeError:x=pd.read_csv(p,sep=';',encoding='latin-1')
    x=x.dropna(axis=1,how='all').dropna(subset=[x.columns[0]])
    t=np.array([float(str(v).replace(',','.')) for v in x.iloc[:,0]]); l=x.iloc[:,1].astype(str).str.strip().values
    ix=np.round(t*FPS).astype(int); o=np.full(ix[-1],'unknown',dtype=object)
    for i in range(len(ix)-1): o[ix[i]:ix[i+1]]=l[i]
    return o
def agg(a,starts,w):
    """media y sd en ventana de w frames centrada en la ventana de 45"""
    n=len(a); c=np.vstack([np.zeros(a.shape[1]),np.cumsum(a,0)]); c2=np.vstack([np.zeros(a.shape[1]),np.cumsum(a*a,0)])
    m=starts+WINDOW_SIZE//2; lo=np.clip(m-w//2,0,n); hi=np.clip(m+w//2+1,0,n); k=(hi-lo)[:,None]
    mu=(c[hi]-c[lo])/k; return mu,np.sqrt(np.maximum((c2[hi]-c2[lo])/k-mu**2,0))
def load():
    lab={cl(os.path.splitext(os.path.basename(f))[0]):f for f in glob.glob(B+'labels/*.csv')}
    out=[]
    EX=set(os.environ.get('CIN_EXTRA','').split(','))-{''}   # clips recuperados (videos_recuperados/) a incluir, p.ej. 13ohhembrassensdia17clip
    for f in sorted(glob.glob(B+'videos/*_filtered.csv'))+sorted(glob.glob(B+'videos_recuperados/*_filtered.csv')):
        k=cl(os.path.basename(f))
        if k not in lab or k not in TR|TE|EX: print('omitido',k); continue
        df=pd.read_csv(f,header=[0,1,2]); df.columns=['_'.join(c).strip() for c in df.columns]
        lik=df.loc[:,df.columns.str.contains('likelihood')].apply(pd.to_numeric,errors='coerce').fillna(0).values
        df=df.loc[:,~df.columns.str.contains('likelihood')].apply(pd.to_numeric,errors='coerce').interpolate().bfill().ffill()
        df=pd.DataFrame(savgol_filter(df.values,7,2,axis=0),columns=df.columns)
        F,E=extract_features(df); X,St=create_windows(F,E); s=np.arange(len(X))*STEP_SIZE
        fl=frame_labels(lab[k]); y=[]
        for a in s:
            w=fl[a:a+WINDOW_SIZE]
            if len(w)==0: y.append('unknown');continue
            l,q=Counter(w).most_common(1)[0]; y.append(l if q/len(w)>=.5 else 'mixed')
        y=np.array(y)
        # señales extra: longitud/extension corporal relativa a la mediana del video (v06 las normaliza y las pierde), rapideces, likelihood
        xy=df[[c for c in df if c.endswith(('_x','_y'))]].values.reshape(len(df),-1,2)[:len(F)]
        ln=E['scale']/np.median(E['scale']); sp=np.sqrt(((xy-xy.mean(1,keepdims=True))**2).sum(2)).mean(1); sp=sp/np.median(sp)
        pxv=np.r_[0,np.linalg.norm(np.diff(xy,axis=0),axis=2).mean(1)]/np.median(E['scale'])
        ex=np.c_[ln,sp,pxv,E['centroid_speed'],E['overall_speed'],E['rel_speed'],E['elongation'],np.abs(E['body_angular_vel']),lik[:len(F)].mean(1)]
        base=np.c_[X.mean(1),X.std(1),X.min(1),X.max(1),St]
        ctx=[np.c_[agg(ex,s,w)] for w in (45,91,151,301)]
        m=np.isin(y,CL)
        out.append(dict(id=k,rat=k[:2],ses=re.sub('clip.*','',k),test=k in TE,X=X[m].astype('f4'),S=St[m],H=base[m].astype('f4'),C=np.c_[tuple(ctx)][m].astype('f4'),y=np.array([CL.index(v) for v in y[m]]),start=s[m]))
    return out
def smooth(p,v,st,size=7):
    o=p.copy()
    for a in np.unique(v):
        i=np.where(v==a)[0]; i=i[np.argsort(st[i])]; o[i]=uniform_filter1d(p[i],size,axis=0,mode='nearest')
    return o
