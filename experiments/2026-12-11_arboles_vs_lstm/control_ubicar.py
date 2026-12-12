"""Control positivo de ubicar_clips: clips 1-4 de 13 DIA13 PRE (video conocido). Verdad = coincidencia de pixeles;
estimacion = metodo de etiquetas con el HGB entrenado SIN esos 4 clips."""
import sys; sys.argv=['x']
from common import *
import joblib,cv2
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
exec(open('ubicar_clips.py').read().split('D=joblib.load')[0].split('S_=')[1].split('\n',1)[1])  # trae feats()
C_='/tmp/claude-1000/s/687287961077/scratchpad/control/'; ses='13-OH-HEMBRAS-SENS_DIA13_PRE'
def small(p,n=None):
    cap=cv2.VideoCapture(p); o=[]
    while n is None or len(o)<n:
        ok,f=cap.read()
        if not ok: break
        o.append(cv2.resize(cv2.cvtColor(f,cv2.COLOR_BGR2GRAY),(64,36),interpolation=cv2.INTER_AREA).astype('f4'))
    return np.stack(o)
S=small(C_+ses+'.mp4')
D=joblib.load('data.joblib'); clips=[d['id'] for d in D if d['id'].startswith('13ohhembrassensdia13pre')]; print(clips)
T=[d for d in D if d['id'] not in clips]; Xt=np.vstack([np.c_[d['H'],d['C']] for d in T]); yt=np.concatenate([d['y'] for d in T])
m=HistGradientBoostingClassifier(max_iter=300,learning_rate=.08,random_state=0).fit(Xt,yt,sample_weight=compute_sample_weight('balanced',yt))
P=m.predict_proba(feats(glob.glob(C_+'*filtered.csv')[0])); L=np.log(P+1e-3)
for c in sorted(glob.glob(B+'labels/13-OH-HEMBRAS-SENS_DIA13_PRE clip*.csv')):
    v=glob.glob(B+'videos/'+os.path.basename(c)[:-4]+'.mp4')[0]; q=small(v,60)
    e=np.array([((S[o:o+60]-q)**2).mean() for o in range(len(S)-60)]); gt=e.argmin()
    fl=frame_labels(c); w=[]
    for a in range(0,len(fl)-WINDOW_SIZE,STEP_SIZE):
        l,qq=Counter(fl[a:a+WINDOW_SIZE]).most_common(1)[0]; w.append(CL.index(l) if l in CL and qq/WINDOW_SIZE>=.5 else -1)
    w=np.array(w); ok=w>=0; n=len(w); sc=np.array([L[o:o+n][ok,w[ok]].mean() for o in range(len(P)-n)]); o=sc.argmax()
    far=np.abs(np.arange(len(sc))-o)>n; z=(sc[o]-np.median(sc))/sc.std()
    print(f'{os.path.basename(c)[:-4]:40s} verdad {gt/30:7.1f} s (mse {e.min():.1f} vs mediana {np.median(e):.0f})  estimado {o*STEP_SIZE/30:7.1f} s  error {(o*STEP_SIZE-gt)/30:+.1f} s  z {z:.1f}  2o lejos {sc[far].max():.2f} vs {sc[o]:.2f}')
