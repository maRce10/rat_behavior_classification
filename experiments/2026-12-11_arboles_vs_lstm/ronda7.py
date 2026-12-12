"""Mejor modelo (H,C,P,N) con probabilidades crudas guardadas, para (a) sumar clips recuperados y (b) reponderar Grooming antes del HMM.
Uso: CIN_EXTRA=... python ronda7.py <etiqueta>. Guarda res_ronda7_<etiqueta>.joblib con p, pri, A por video y semilla."""
import sys
from ronda4 import *
tag=sys.argv[1]; K=['H','C','P','N']; out={'y':{d['id']:d['y'] for d in D},'start':{d['id']:d['start'] for d in D},'rat':{d['id']:d['rat'] for d in D}}
for s in (0,1,2,3):
    for r in sorted({d['rat'] for d in D}):
        a=[d for d in D if d['rat']!=r]; b=[d for d in D if d['rat']==r]; X=np.hstack([cat(a,k) for k in K]); y=cat(a,'y')
        n=np.bincount(y,minlength=5); w=len(y)/5/n
        m=HG(max_iter=200,learning_rate=.06,max_leaf_nodes=15,min_samples_leaf=60,l2_regularization=5,max_features=.2,early_stopping=False,random_state=s).fit(X,y,sample_weight=w[y])
        t=np.ones((5,5))
        for d in a: mm=np.diff(d['start'])==5; np.add.at(t,(d['y'][:-1][mm],d['y'][1:][mm]),1)
        pri=n*w; pri=pri/pri.sum(); A_=np.log(t/t.sum(1,keepdims=True))
        for d in b: out[s,d['id']]=(m.predict_proba(np.hstack([d[k] for k in K])),pri,A_)
    print(tag,'semilla',s,'lista',flush=True)
joblib.dump(out,f'res_ronda7_{tag}.joblib')
