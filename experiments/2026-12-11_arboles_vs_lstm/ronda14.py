"""Ronda 14: ajuste anidado de hiperparámetros del modelo actual (árboles con H,C,P,N; N de DINOv2).
Externo: rata fuera (14). Interno: con las 13 ratas de entrenamiento, 4 grupos de ratas; para cada configuración de árboles se
predicen los 4 grupos y se elige, junto con la fuerza del suavizado (tau) y el peso de Grooming (g), la combinación con mayor
F1 macro interno. Luego se entrena con las 13 ratas (4 semillas) y se evalúa una vez en la rata fuera.
tau: la matriz de transición del HMM se eleva a tau y se renormaliza (tau>1 = conductas más persistentes).
Uso: IMG=dino CIN_EXTRA=... python ronda14.py [n_externos_en_paralelo] -> res_ronda14.joblib
Cada rata se guarda en ronda14_ratas/<rata>.joblib apenas termina (se retoma si se interrumpe). Si ronda14_parte1.log tiene la
elección interna de una rata (líneas "rata XX: config C tau T g G F1 interno F"), se usa sin repetir la búsqueda interna
(mismo procedimiento determinista: semilla 0, grupos por crc32)."""
import sys,time,itertools,zlib,re
from ronda4 import *
from joblib import Parallel,delayed
from sklearn.metrics import f1_score
NJ=int(sys.argv[1]) if len(sys.argv)>1 else 7; TH=max(1,32//NJ); os.environ['OMP_NUM_THREADS']=str(TH)
K=['H','C','P','N']; G=(1,1.5,2,3,4,6); TAU=(0.5,1,1.5,2,3)
BASE=dict(max_iter=200,learning_rate=.06,max_leaf_nodes=15,min_samples_leaf=60,l2_regularization=5,max_features=.2)
rg=np.random.RandomState(0); GRID=dict(it_lr=[(200,.06),(400,.03),(600,.03),(300,.1),(800,.02)],max_leaf_nodes=[7,15,31],
    min_samples_leaf=[20,60,150],l2_regularization=[1,5,20],max_features=[.1,.2,.4])
CF=[BASE]
while len(CF)<16:
    it,lr=GRID['it_lr'][rg.randint(5)]; c=dict(max_iter=it,learning_rate=lr,**{k:v[rg.randint(len(v))] for k,v in GRID.items() if k!='it_lr'})
    if c not in CF: CF.append(c)
def viterbi(p,st,pri,A_):
    e=np.log(p/pri+1e-6); n=len(p); b=np.zeros((n,5),int); s=np.log(pri)+e[0]
    for i in range(1,n):
        T=s[:,None]+(A_ if st[i]-st[i-1]<=15 else np.log(pri)[None]); b[i]=T.argmax(0); s=T.max(0)+e[i]
    o=np.zeros(n,int); o[-1]=s.argmax()
    for i in range(n-1,0,-1): o[i-1]=b[i,o[i]]
    return o
def fit(a,c,seed):
    X=np.hstack([cat(a,k) for k in K]); y=cat(a,'y'); n=np.bincount(y,minlength=5); w=len(y)/5/n
    m=HG(early_stopping=False,random_state=seed,**c).fit(X,y,sample_weight=w[y])
    t=np.ones((5,5))
    for d in a: mm=np.diff(d['start'])==5; np.add.at(t,(d['y'][:-1][mm],d['y'][1:][mm]),1)
    pri=n*w; return m,pri/pri.sum(),t/t.sum(1,keepdims=True)
def A_tau(T,tau): Q=T**tau; return np.log(Q/Q.sum(1,keepdims=True))
def decode(p,d,pri,T,tau,g): q=p*np.r_[1,g,1,1,1]; return viterbi(q/q.sum(1,keepdims=True),d['start'],pri,A_tau(T,tau))
CK='ronda14_ratas/'; os.makedirs(CK,exist_ok=True)
PREV={}
if os.path.exists('ronda14_parte1.log'):
    for l in open('ronda14_parte1.log'):
        m_=re.match(r'rata (\S+): config (\d+) tau (\S+) g (\S+) F1 interno (\S+)',l)
        if m_: PREV[m_[1]]=(int(m_[2]),float(m_[3]),float(m_[4]),float(m_[5]))
def externo(r):
    if os.path.exists(CK+r+'.joblib'): return joblib.load(CK+r+'.joblib')
    t0=time.time(); tr=[d for d in D if d['rat']!=r]; te=[d for d in D if d['rat']==r]
    rr=sorted({d['rat'] for d in tr}); g_=np.random.RandomState(zlib.crc32(r.encode())); g_.shuffle(rr); grp={x:i%4 for i,x in enumerate(rr)}
    best=(-1,None)
    if r in PREV: ci,tau,g,f=PREV[r]; best=(f,(ci,tau,g))
    for ci,c in (enumerate(CF) if r not in PREV else []):
        P=[]
        for f in range(4):
            a=[d for d in tr if grp[d['rat']]!=f]; b=[d for d in tr if grp[d['rat']]==f]; m,pri,T=fit(a,c,0)
            P+= [(d,m.predict_proba(np.hstack([d[k] for k in K])),pri,T) for d in b]
        y=np.concatenate([d['y'] for d,_,_,_ in P])
        for tau,g in itertools.product(TAU,G):
            s=f1_score(y,np.concatenate([decode(p,d,pri,T,tau,g) for d,p,pri,T in P]),average='macro')
            if s>best[0]: best=(s,(ci,tau,g))
    ci,tau,g=best[1]; out={}
    for seed in range(4):
        m,pri,T=fit(tr,CF[ci],seed)
        for d in te: p=m.predict_proba(np.hstack([d[k] for k in K])); out[seed,d['id']]=(p,decode(p,d,pri,T,tau,g))
    print(f'rata {r}: config {ci} tau {tau} g {g} F1 interno {best[0]:.3f} ({(time.time()-t0)/60:.0f} min)'+(' [elección de la parte 1]' if r in PREV else ''),flush=True)
    res_=(r,(ci,tau,g,best[0]),out); joblib.dump(res_,CK+r+'.joblib'); return res_
if __name__=='__main__':
    for i,c in enumerate(CF): print(i,c,flush=True)
    rr=sorted({d['rat'] for d in D}); rr=[r for r in rr if r not in PREV]+[r for r in rr if r in PREV]   # búsquedas completas primero
    R=Parallel(n_jobs=NJ,backend='loky')(delayed(externo)(r) for r in rr)
    res={'cf':CF,'eleccion':{r:e for r,e,_ in R}}
    for _,_,o in R: res.update(o)
    joblib.dump(res,'res_ronda14.joblib')
