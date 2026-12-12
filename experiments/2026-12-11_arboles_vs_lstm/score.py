from common import *; import joblib
from sklearn.metrics import f1_score,accuracy_score,recall_score,confusion_matrix
D=joblib.load('data.joblib'); A=[d for d in D if not d['test']]; T=[d for d in D if d['test']]
R_=joblib.load('res_hgb.joblib')
try: R_.update(joblib.load('res_lstm.joblib'))
except Exception as e: print(e)
l=[v for k,v in R_.items() if k[0]=='test' and 'LSTM' in k]
if l: R_['test','LSTM','ens3']=np.mean(l,0)
for e in ('cv','test'):
    for a in [v for v in [(e,'HGB','base+ctx')] if v in R_ and (e,'ET','base+ctx') in R_]: R_[e,'HGB+ET','base+ctx']=R_[a]+R_[e,'ET','base+ctx']
    ll=R_.get((e,'LSTM','ens3' if e=='test' else 42))
    if ll is not None: R_[e,'HGB+ET+LSTM','ctx']=(R_[e,'HGB+ET','base+ctx']/2+ll)/2
ya=np.concatenate([d['y'] for d in A]); yt=np.concatenate([d['y'] for d in T])
idt=np.concatenate([[d['id']]*len(d['y']) for d in T]); m16=~np.char.startswith(idt,'04ohhembrassensdia13preclip1')
def show(n,y,p): print(f"{n:34s} acc {accuracy_score(y,p):.3f} F1m {f1_score(y,p,average='macro'):.3f} | F1",*(f'{c[:5]} {v:.2f}' for c,v in zip(CL,f1_score(y,p,average=None,labels=range(5)))),'| rec Inm %.2f'%recall_score(y,p,average=None)[2])
for k,v in sorted(R_.items(),key=str):
    p=v.argmax(1)
    if k[0]=='cv': show('CV-rata '+' '.join(map(str,k[1:])),ya,p)
    else: show('TEST16 '+' '.join(map(str,k[1:])),yt[m16],p[m16]); show('TEST17 '+' '.join(map(str,k[1:])),yt,p)
for k in [('cv','HGB+ET','base+ctx'),('test','HGB+ET','base+ctx')]:
    print(k);print(confusion_matrix(ya if k[0]=='cv' else yt,R_[k].argmax(1)))
