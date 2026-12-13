"""Ronda 9: el paso de combinación con redes en vez de árboles, sobre los mismos rasgos del modelo actual (rasgos9.npz).
  mlp = red densa por ventana; tcn = red convolucional temporal (dilatada, no causal, ~±10 s) sobre la secuencia de ventanas.
Rata fuera, 4 semillas, pesos balanceados por clase, hiperparámetros fijos (no ajustados con las ratas evaluadas).
Uso (Python con torch/GPU): python ronda9.py mlp|tcn [rasgos.npz] [sufijo]  -> prob9_<modelo>.npz con las probabilidades por semilla y video."""
import sys,numpy as np,torch,torch.nn as nn
M=sys.argv[1]; dev='cuda'; FN=sys.argv[2] if len(sys.argv)>2 else 'rasgos9.npz'; SUF=sys.argv[3] if len(sys.argv)>3 else ''
Z=np.load(FN); V=sorted(k[2:] for k in Z if k.startswith('X|')); X={v:Z['X|'+v] for v in V}; Y={v:Z['y|'+v] for v in V}
rat={v:v[:2] for v in V}; rats=sorted(set(rat.values())); F=X[V[0]].shape[1]
class MLP(nn.Module):
    def __init__(s): super().__init__(); s.f=nn.Sequential(nn.Dropout(0.1),nn.Linear(F,256),nn.ReLU(),nn.Dropout(0.3),nn.Linear(256,128),nn.ReLU(),nn.Dropout(0.3),nn.Linear(128,5))
    def forward(s,x): return s.f(x)
class TCN(nn.Module):
    def __init__(s,c=96):
        super().__init__(); s.inp=nn.Sequential(nn.Dropout(0.2),nn.Conv1d(F,c,1))
        s.b=nn.ModuleList([nn.Sequential(nn.ReLU(),nn.Conv1d(c,c,3,dilation=d,padding=d),nn.ReLU(),nn.Dropout(0.3),nn.Conv1d(c,c,1)) for d in (1,2,4,8,16,32)])
        s.out=nn.Conv1d(c,5,1)
    def forward(s,x):   # x: (1,T,F)
        h=s.inp(x.transpose(1,2))
        for b in s.b: h=h+b(h)
        return s.out(torch.relu(h)).transpose(1,2)
out={}
for seed in range(4):
    for r in rats:
        tr=[v for v in V if rat[v]!=r]; te=[v for v in V if rat[v]==r]
        A=np.vstack([X[v] for v in tr]); mu=np.nanmean(A,0); sd=np.nanstd(A,0)+1e-6
        nz=lambda a:torch.tensor(np.clip(np.nan_to_num((a-mu)/sd),-10,10),dtype=torch.float32,device=dev)
        y=np.concatenate([Y[v] for v in tr]); n=np.bincount(y,minlength=5); w=torch.tensor(len(y)/5/n,dtype=torch.float32,device=dev)
        torch.manual_seed(seed); np.random.seed(seed); lossf=nn.CrossEntropyLoss(weight=w)
        if M=='mlp':
            m=MLP().to(dev); opt=torch.optim.AdamW(m.parameters(),1e-3,weight_decay=1e-2); Xt=nz(A); yt=torch.tensor(y,device=dev)
            for ep in range(30):
                m.train(); perm=torch.randperm(len(yt),device=dev)
                for i in range(0,len(yt),512):
                    b=perm[i:i+512]; opt.zero_grad(); lossf(m(Xt[b]),yt[b]).backward(); opt.step()
            m.eval()
            with torch.no_grad():
                for v in te: out[f'{seed}|{v}']=torch.softmax(m(nz(X[v])),1).cpu().numpy()
        else:
            m=TCN().to(dev); opt=torch.optim.AdamW(m.parameters(),1e-3,weight_decay=1e-2); S={v:(nz(X[v])[None],torch.tensor(Y[v],device=dev)) for v in tr}
            for ep in range(60):
                m.train(); order=np.random.permutation(tr); opt.zero_grad()
                for k,v in enumerate(order):
                    xv,yv=S[v]; L=xv.shape[1]
                    if L>400: a=np.random.randint(0,L-400); xv,yv=xv[:,a:a+400],yv[a:a+400]   # recorte aleatorio
                    (lossf(m(xv)[0],yv)/8).backward()
                    if k%8==7: opt.step(); opt.zero_grad()
                opt.step(); opt.zero_grad()
            m.eval()
            with torch.no_grad():
                for v in te: out[f'{seed}|{v}']=torch.softmax(m(nz(X[v])[None])[0],1).cpu().numpy()
    print(M,'semilla',seed,'lista',flush=True)
np.savez_compressed(f'prob9_{M}{SUF}.npz',**out)
