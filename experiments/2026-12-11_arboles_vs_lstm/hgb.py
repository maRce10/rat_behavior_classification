from common import *; import joblib
from sklearn.ensemble import HistGradientBoostingClassifier as H, ExtraTreesClassifier as ET
from sklearn.model_selection import GroupKFold
D=joblib.load('data.joblib'); A=[d for d in D if not d['test']]; T=[d for d in D if d['test']]
cat=lambda L,k:np.concatenate([d[k] for d in L]); vid=lambda L:np.concatenate([[d['id']]*len(d['y']) for d in L]); rat=lambda L:np.concatenate([[d['rat']]*len(d['y']) for d in L])
feats={'base':lambda L:cat(L,'H'),'base+ctx':lambda L:np.c_[cat(L,'H'),cat(L,'C')]}
mk={'HGB':lambda:H(max_iter=200,learning_rate=.06,max_leaf_nodes=15,min_samples_leaf=60,l2_regularization=5,max_features=.2,class_weight='balanced',early_stopping=False,random_state=0),
    'ET':lambda:ET(500,min_samples_leaf=5,max_features=.1,class_weight='balanced',n_jobs=12,random_state=0)}
y,yt=cat(A,'y'),cat(T,'y'); res={}
for fn,f in feats.items():
    X,Xt=f(A),f(T)
    for mn,m in mk.items():
        o=np.zeros((len(y),5))
        for a,b in GroupKFold(5).split(X,y,rat(A)): o[b]=m().fit(X[a],y[a]).predict_proba(X[b])
        res['cv',mn,fn]=smooth(o,vid(A),cat(A,'start')); res['test',mn,fn]=smooth(m().fit(X,y).predict_proba(Xt),vid(T),cat(T,'start')); print('ok',mn,fn,flush=True)
joblib.dump(res,'res_hgb.joblib')
