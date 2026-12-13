"""Ubica los 3 clips sin video dentro de las sesiones completas: HGB entrenado con los 68 videos predice probabilidades
en cada sesion; se desliza la secuencia de etiquetas de anotador 1 y se busca el desfase con mayor log-verosimilitud."""
from common import *
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
S_='/tmp/claude-1000/s/687287961077/scratchpad/recuperar/'
def feats(f):
    df=pd.read_csv(f,header=[0,1,2]); df.columns=['_'.join(c).strip() for c in df.columns]
    lik=df.loc[:,df.columns.str.contains('likelihood')].apply(pd.to_numeric,errors='coerce').fillna(0).values
    df=df.loc[:,~df.columns.str.contains('likelihood')].apply(pd.to_numeric,errors='coerce').interpolate().bfill().ffill()
    df=pd.DataFrame(savgol_filter(df.values,7,2,axis=0),columns=df.columns)
    F,E=extract_features(df); X,St=create_windows(F,E); s=np.arange(len(X))*STEP_SIZE
    xy=df[[c for c in df if c.endswith(('_x','_y'))]].values.reshape(len(df),-1,2)[:len(F)]
    ln=E['scale']/np.median(E['scale']); sp=np.sqrt(((xy-xy.mean(1,keepdims=True))**2).sum(2)).mean(1); sp=sp/np.median(sp)
    pxv=np.r_[0,np.linalg.norm(np.diff(xy,axis=0),axis=2).mean(1)]/np.median(E['scale'])
    ex=np.c_[ln,sp,pxv,E['centroid_speed'],E['overall_speed'],E['rel_speed'],E['elongation'],np.abs(E['body_angular_vel']),lik[:len(F)].mean(1)]
    base=np.c_[X.mean(1),X.std(1),X.min(1),X.max(1),St]
    return np.c_[base,np.c_[tuple(np.c_[agg(ex,s,w)] for w in (45,91,151,301))]].astype('f4')
D=joblib.load('data.joblib'); Xt=np.vstack([np.c_[d['H'],d['C']] for d in D]); yt=np.concatenate([d['y'] for d in D])
m=HistGradientBoostingClassifier(max_iter=300,learning_rate=.08,random_state=0).fit(Xt,yt,sample_weight=compute_sample_weight('balanced',yt))
ses={os.path.basename(f).split('DLC_')[0]:m.predict_proba(feats(f)) for f in glob.glob(S_+'*_filtered.csv')}
cand={'04-OH-HEMBRAS-SENS_DIA10_clip':'04-OH-HEMBRAS-SENS_DIA10','13-OH-HEMBRAS-SENS_DIA17_clip':'13-OH-HEMBRAS-SENS_DIA17','17-OH-HEMBRAS-SENS_DIA10_PRE_clip':'17-OH-HEMBRAS-SENS_DIA10'}
res={}
for c,pre in cand.items():
    fl=frame_labels(B+'labels/'+c+'.csv'); w=[]
    for a in range(0,len(fl)-WINDOW_SIZE,STEP_SIZE):
        l,q=Counter(fl[a:a+WINDOW_SIZE]).most_common(1)[0]; w.append(CL.index(l) if l in CL and q/WINDOW_SIZE>=.5 else -1)
    w=np.array(w); ok=w>=0
    print(f'\n== {c}: {len(fl)/FPS:.1f} s, etiquetas', dict(Counter(np.array(CL+["?"])[w])))
    for s,P in ses.items():
        if not s.startswith(pre): continue
        L=np.log(P+1e-3); n=len(w); sc=np.array([L[o:o+n][ok,w[ok]].mean() for o in range(len(P)-n)])
        acc=np.array([(P[o:o+n].argmax(1)[ok]==w[ok]).mean() for o in range(len(P)-n)])
        o=sc.argmax(); far=np.abs(np.arange(len(sc))-o)>n; o2=np.where(far)[0][sc[far].argmax()]
        z=(sc[o]-np.median(sc))/sc.std()
        print(f'  {s:32s} mejor t={o*STEP_SIZE/FPS:7.1f} s  logv {sc[o]:.2f} (2o lejos {sc[o2]:.2f} en {o2*STEP_SIZE/FPS:.0f} s; mediana {np.median(sc):.2f}; z {z:.1f})  acuerdo {acc[o]:.2f}')
        res[c,s]=(o*STEP_SIZE,sc,acc)
joblib.dump(res,S_+'ubicar.joblib')
