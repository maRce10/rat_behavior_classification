from common import *; import joblib
pd.set_option('display.width',220,'display.max_rows',300,'display.max_columns',30)
b=[];g=Counter();tr_=Counter()
for f in sorted(glob.glob(B+'labels/*.csv')):
    k=cl(os.path.splitext(os.path.basename(f))[0])
    try:x=pd.read_csv(f,sep=';')
    except UnicodeDecodeError:x=pd.read_csv(f,sep=';',encoding='latin-1')
    if x.shape[1]>2:
        for a,c in zip(x.iloc[:,1].astype(str).str.strip(),x.iloc[:,2].astype(str).str.strip()):
            if c!='nan': g[a,c]+=1
    l=x.iloc[:,1].astype(str).str.strip().values; c=np.r_[0,np.flatnonzero(l[1:]!=l[:-1])+1,len(l)]
    for i in range(len(c)-1):
        b.append((k,k[:2],re.sub('clip.*','',k),l[c[i]],(c[i+1]-c[i])/10))
        if i: tr_[l[c[i-1]],l[c[i]]]+=1
b=pd.DataFrame(b,columns='id rat ses lab dur'.split()); b=b[b.lab.isin(CL)]
print('BOUTS (s)\n',b.groupby('lab').dur.describe(percentiles=[.1,.25,.5,.75,.9]).round(2))
print('TRANSICIONES\n',pd.Series(tr_).unstack(fill_value=0))
print('SEGUNDOS POR SESION\n',b.pivot_table(index='ses',columns='lab',values='dur',aggfunc='sum',fill_value=0).round(0))
print('GROOMING por video\n',b[b.lab=='Grooming'].groupby('id').dur.agg(['count','sum','median','max']))
print('COL 3',g.most_common(30))
D=joblib.load('data.joblib'); C=np.concatenate([d['C'] for d in D]); y=np.concatenate([d['y'] for d in D]); n='largo ext pxv centroide rapidez nariz elong giro lik'.split()
from sklearn.metrics import roc_auc_score
for a,c in ((4,2),(1,2)):
    m=np.isin(y,[a,c]); print('AUC univariado',CL[a],'vs',CL[c])
    for w,j in zip((45,91,151,301),range(4)): print(w,{q+s:round(roc_auc_score(y[m]==a,C[m,j*18+t*9+i]),2) for t,s in ((0,'_m'),(1,'_sd')) for i,q in enumerate(n)})
