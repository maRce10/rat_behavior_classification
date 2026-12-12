from common import *; import joblib,random,tensorflow as tf
from tensorflow.keras.layers import *; from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping,ReduceLROnPlateau
from sklearn.model_selection import GroupKFold,train_test_split
from sklearn.utils.class_weight import compute_class_weight
tf.config.threading.set_intra_op_parallelism_threads(12)
exec(next(c for c in ch if 'def make_focal_loss' in c).split('def save_confusion_matrix')[0])
D=joblib.load('data.joblib'); A=[d for d in D if not d['test']]; T=[d for d in D if d['test']]
cat=lambda L,k:np.concatenate([d[k] for d in L]); vid=lambda L:np.concatenate([[d['id']]*len(d['y']) for d in L])
def run(tr,va,te,seed=42):
    np.random.seed(seed);random.seed(seed);tf.random.set_seed(seed)
    X,S,y=cat(tr,'X'),cat(tr,'S'),cat(tr,'y'); mu,sd=X.mean((0,1),dtype='f8'),X.std((0,1),dtype='f8'); sd[sd==0]=1; ms,ss=S.mean(0),S.std(0)
    g=lambda L:[((cat(L,'X')-mu)/sd).astype('f4'),((cat(L,'S')-ms)/ss).astype('f4')]
    w=np.sqrt(compute_class_weight('balanced',classes=np.arange(5),y=y)); e=np.eye(5,dtype='f4')
    i=Input((45,X.shape[2])); x=LSTM(128,return_sequences=True)(i);x=BatchNormalization()(x);x=Dropout(.4)(x);x=LSTM(64)(x);x=BatchNormalization()(x);x=Dropout(.4)(x)
    j=Input((12,));s=Dense(16,activation='relu')(j);s=Dropout(.2)(s);c=Concatenate()([x,s]);c=Dense(64,activation='relu')(c);c=Dropout(.3)(c)
    m=Model([i,j],Dense(5,activation='softmax')(c)); m.compile('adam',make_focal_loss(w,2.0),metrics=['accuracy'])
    h=m.fit(g(tr),e[y],epochs=50,batch_size=256,validation_data=(g(va),e[cat(va,'y')]),verbose=0,callbacks=[EarlyStopping(monitor='val_loss',patience=5,restore_best_weights=True),ReduceLROnPlateau(monitor='val_loss',factor=.5,patience=3,min_lr=1e-5)])
    print('epocas',len(h.history['loss']),flush=True)
    return smooth(m.predict(g(te),batch_size=1024,verbose=0),vid(te),cat(te,'start'))
res={}
a,b=train_test_split(sorted(d['id'] for d in A),test_size=.2,random_state=42,shuffle=True); by={d['id']:d for d in A}
for s in (42,1,2): res['test','LSTM',s]=run([by[k] for k in sorted(a)],[by[k] for k in sorted(b)],T,s)
joblib.dump(res,'res_lstm.joblib')
rats=np.array([d['rat'] for d in A]); o={}
for f,(p,q) in enumerate(GroupKFold(5).split(A,groups=np.array(rats))):
    ur=np.unique(rats[p]); vr=np.random.RandomState(f).choice(ur,2,replace=False)
    tr=[A[k] for k in p if rats[k] not in vr]; va=[A[k] for k in p if rats[k] in vr]; te=[A[k] for k in q]
    P=run(tr,va,te); n=0
    for d in te: o[d['id']]=P[n:n+len(d['y'])]; n+=len(d['y'])
res['cv','LSTM',42]=np.concatenate([o[d['id']] for d in A]); joblib.dump(res,'res_lstm.joblib'); print('listo')
