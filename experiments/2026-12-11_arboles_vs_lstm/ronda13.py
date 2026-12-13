"""Ronda 13: modelo actual (árboles con H,C,P,N; N de DINOv2) + rasgos de una red de video autosupervisada (vid_rasgos.py).
VID=vmae (VideoMAE ViT-B) o VID=vjepa (V-JEPA 2 ViT-L). PCA 48 no supervisada; media y sd en 3, 11 y 37 pasos de 4 fotogramas
(0,4, 1,5 y 5 s), como R3D-18 en la ronda 6. Uso: IMG=dino VID=... CIN_EXTRA=... python ronda13.py -> res_ronda13_<VID>.joblib"""
import os
from ronda4 import *
VID=os.environ['VID']; ZV={d['id']:np.load(f"{VID}/{d['id']}.npy").astype('f4') for d in D}
g=np.random.RandomState(0); smp=np.vstack([z[g.choice(len(z),min(300,len(z)),replace=False)] for z in ZV.values()])
pcv=PCA(48,random_state=0).fit(smp); print('varianza',VID,round(pcv.explained_variance_ratio_.sum(),2),flush=True)
for d in D:
    f=pcv.transform(ZV[d['id']]); s3=(d['start']+WINDOW_SIZE//2)//4-WINDOW_SIZE//2
    d['V']=np.c_[tuple(np.c_[agg(f,s3,w)] for w in (3,11,37))].astype('f4')
K=['H','C','P','N','V']; out={'y':{d['id']:d['y'] for d in D},'start':{d['id']:d['start'] for d in D},'rat':{d['id']:d['rat'] for d in D}}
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
joblib.dump(out,f'res_ronda13_{VID}.joblib')
