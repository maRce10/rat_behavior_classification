"""Ronda 10: DINOv2 ViT-B/14 (dino_rasgos.py) en vez de EfficientNetV2-S como red de imagen; todo lo demás igual.
Uso: IMG=dino CIN_EXTRA=... python ronda10.py -> res_ronda10_dino.joblib (árboles, mismo formato que ronda 7/8) y rasgos10.npz (para la red temporal)."""
from ronda4 import *
assert IMG=='dino'
K=['H','C','P','N']; out={'y':{d['id']:d['y'] for d in D},'start':{d['id']:d['start'] for d in D},'rat':{d['id']:d['rat'] for d in D}}
ex={}
for d in D: ex['X|'+d['id']]=np.hstack([d[k] for k in K]).astype('f4'); ex['y|'+d['id']]=d['y']; ex['s|'+d['id']]=d['start']
np.savez_compressed('rasgos10.npz',**ex)
for s in (0,1,2,3):
    for r in sorted({d['rat'] for d in D}):
        a=[d for d in D if d['rat']!=r]; b=[d for d in D if d['rat']==r]; X=np.hstack([cat(a,k) for k in K]); y=cat(a,'y')
        n=np.bincount(y,minlength=5); w=len(y)/5/n
        m=HG(max_iter=200,learning_rate=.06,max_leaf_nodes=15,min_samples_leaf=60,l2_regularization=5,max_features=.2,early_stopping=False,random_state=s).fit(X,y,sample_weight=w[y])
        t=np.ones((5,5))
        for d in a: mm=np.diff(d['start'])==5; np.add.at(t,(d['y'][:-1][mm],d['y'][1:][mm]),1)
        pri=n*w; pri=pri/pri.sum(); A_=np.log(t/t.sum(1,keepdims=True))
        for d in b: out[s,d['id']]=(m.predict_proba(np.hstack([d[k] for k in K])),pri,A_)
    print('semilla',s,'lista',flush=True)
joblib.dump(out,'res_ronda10_dino.joblib')
