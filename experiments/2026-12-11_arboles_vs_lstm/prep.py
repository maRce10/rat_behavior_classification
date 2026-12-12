from common import *; import joblib
D=load(); joblib.dump(D,os.path.dirname(os.path.abspath(__file__))+'/data.joblib')
print(len(D),'videos; train',sum(not d['test'] for d in D),'test',sum(d['test'] for d in D))
for t in (0,1): print('test' if t else 'train',{CL[k]:v for k,v in sorted(Counter(np.concatenate([d['y'] for d in D if d['test']==t])).items())})
