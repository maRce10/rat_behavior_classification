"""Concordancia a cuatro niveles (ventana, duración, episodios, presencia) para el modelo actual (ronda 10: árboles con rasgos DINOv2,
peso de Grooming anidado; rata fuera) frente a anotador 1, y para anotador 2 frente a anotador 1 (techo humano).
Unidad temporal: ventanas de 45 fotogramas cada 5 (1/6 s). Un episodio = racha de ventanas consecutivas con la misma
conducta (se toleran huecos <= 15 fotogramas, que son ventanas de transición sin etiqueta mayoritaria)."""
import joblib,numpy as np,os,glob,warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import f1_score,cohen_kappa_score
CL=['Desplazamiento','Grooming','Inmovilidad','Rearing','Resting']; G=(1,1.5,2,3,4,6); DT=5/30
def viterbi(p,st,pri,A_):
    e=np.log(p/pri+1e-6); n=len(p); b=np.zeros((n,5),int); s=np.log(pri)+e[0]
    for i in range(1,n):
        T=s[:,None]+(A_ if st[i]-st[i-1]<=15 else np.log(pri)[None]); b[i]=T.argmax(0); s=T.max(0)+e[i]
    o=np.zeros(n,int); o[-1]=s.argmax()
    for i in range(n-1,0,-1): o[i-1]=b[i,o[i]]
    return o
E=joblib.load('res_ronda7_extra.joblib'); B=joblib.load('res_ronda7_base.joblib'); V=sorted(B['y']); rats=sorted(set(B['rat'][v] for v in V))
# Modelo según NIVELES_MODELO: 'dino' (actual, ronda 10: árboles con rasgos DINOv2), 'arboles_tcn' (ronda 9: árboles + red temporal,
# EfficientNetV2) o 'arboles' (ronda 7: árboles, EfficientNetV2)
import os
NM=os.environ.get('NIVELES_MODELO','dino')
if NM=='dino':
    D10=joblib.load('res_ronda10_dino.joblib')
    for s_ in range(4):
        for v in V: E[s_,v]=D10[s_,v]
elif NM=='arboles_tcn':
    T9=np.load('prob9_tcn.npz')
    for s_ in range(4):
        for v in V: p_,pri_,A0=E[s_,v]; E[s_,v]=((p_+T9[f'{s_}|{v}'])/2,pri_,A0)
def pred(s,v,g): p,pri,A_=E[s,v]; p=p.copy(); p[:,1]*=g; return viterbi(p/p.sum(1,keepdims=True),E['start'][v],pri,A_)
MOD={}
for s in range(4):
    P={g:{v:pred(s,v,g) for v in V} for g in G}
    for r in rats:
        ot=[v for v in V if B['rat'][v]!=r]; yt=np.concatenate([B['y'][v] for v in ot])
        gb=max(G,key=lambda g:f1_score(yt,np.concatenate([P[g][v] for v in ot]),average='macro'))
        for v in V:
            if B['rat'][v]==r: MOD[s,v]=P[gb][v]
# --- Anotador 1 vs anotador 2 en ventanas (como acuerdo.py)
import sys; sys.argv=['x']
from common import frame_labels,cl,WINDOW_SIZE,STEP_SIZE,B as BASE
from collections import Counter
D=os.path.dirname(os.path.abspath(__file__))+'/etiquetas_drive/'; k=lambda f:cl(os.path.splitext(os.path.basename(f))[0])
al={k(f):f for f in glob.glob(D+'anotador1/*.csv')}; si={k(f):f for f in glob.glob(D+'anotador2/*.csv')}
def win(fl):
    o=[]; st=[]
    for a in range(0,len(fl)-WINDOW_SIZE,STEP_SIZE):
        l,q=Counter(fl[a:a+WINDOW_SIZE]).most_common(1)[0]; o.append(l if q/WINDOW_SIZE>=.5 else 'mixed'); st.append(a)
    return np.array(o),np.array(st)
HUM={}
for c in sorted(set(al)&set(si)&set(V)):
    a,s_=frame_labels(al[c]),frame_labels(si[c]); n=min(len(a),len(s_)); x,st=win(a[:n]); z,_=win(s_[:n]); m=np.isin(x,CL)&np.isin(z,CL)
    HUM[c]=(np.array([CL.index(t) for t in x[m]]),np.array([CL.index(t) for t in z[m]]),st[m])
# --- medidas
def bouts(y,st,c):
    o=[]; cur=None
    for i in range(len(y)):
        if y[i]==c and cur is not None and st[i]-st[cur[1]]<=15: cur[1]=i
        else:
            if cur: o.append(cur); cur=None
            if y[i]==c: cur=[i,i]
    if cur: o.append(cur)
    return [(st[a],st[b]+STEP_SIZE) for a,b in o]   # en fotogramas
def match(A,P,thr=.5):
    used=set(); tp=0
    for a in A:
        best=None;bi=0
        for j,p in enumerate(P):
            if j in used: continue
            inter=max(0,min(a[1],p[1])-max(a[0],p[0])); iou=inter/(max(a[1],p[1])-min(a[0],p[0]))
            if iou>bi: bi,best=iou,j
        if best is not None and bi>=thr: used.add(best); tp+=1
    return tp,len(A),len(P)
def ccc(x,y): x,y=np.asarray(x,float),np.asarray(y,float); return 2*np.cov(x,y,bias=True)[0,1]/(x.var()+y.var()+(x.mean()-y.mean())**2) if x.var()+y.var()>0 else np.nan
def niveles(pares):
    """pares: lista de (ref, otro, starts) por video. Devuelve dict por conducta."""
    R={}
    yr=np.concatenate([p[0] for p in pares]); yo=np.concatenate([p[1] for p in pares]); f=f1_score(yr,yo,labels=range(5),average=None)
    for c in range(5):
        dr=[np.sum(a==c)*DT for a,b,s in pares]; do=[np.sum(b==c)*DT for a,b,s in pares]
        br=[bouts(a,s,c) for a,b,s in pares]; bo=[bouts(b,s,c) for a,b,s in pares]
        tp=nA=nP=0
        for x,z in zip(br,bo): t,na,np_=match(x,z); tp+=t;nA+=na;nP+=np_
        pr,rc=tp/max(nP,1),tp/max(nA,1); nr=[len(x) for x in br]; no=[len(x) for x in bo]
        pa=np.array(nr)>0; po=np.array(no)>0
        R[CL[c]]=dict(F1_ventana=f[c],dur_ref=np.mean(dr),dur_sesgo=np.mean(np.subtract(do,dr)),dur_EAM=np.mean(np.abs(np.subtract(do,dr))),dur_CCC=ccc(dr,do),
            ep_ref=np.mean(nr),ep_otro=np.mean(no),ep_CCC=ccc(nr,no),ep_P=pr,ep_R=rc,ep_F1=2*pr*rc/max(pr+rc,1e-9),
            pres_ref=pa.mean(),pres_acuerdo=np.mean(pa==po),pres_sens=po[pa].mean() if pa.any() else np.nan,pres_esp=(~po[~pa]).mean() if (~pa).any() else np.nan)
    return R
import pandas as pd
def tabla(Rs): return pd.DataFrame({k:pd.DataFrame(r).T.stack() for k,r in Rs.items()}).unstack(0) if False else None
def media(lst): return {c:{m:np.nanmean([r[c][m] for r in lst]) for m in lst[0][c]} for c in CL}
mod68=media([niveles([(B['y'][v],MOD[s,v],E['start'][v]) for v in V]) for s in range(4)])
Vh=sorted(HUM); mod45=media([niveles([(B['y'][v],MOD[s,v],E['start'][v]) for v in Vh]) for s in range(4)])
hum45=niveles([HUM[c] for c in Vh])
pd.set_option('display.width',250); pd.set_option('display.max_columns',30)
out=[]
for nom,R in (('Modelo vs anotador 1, 68 videos',mod68),(f'Modelo vs anotador 1, los {len(Vh)} clips con dos anotadores',mod45),(f'anotador 2 vs anotador 1, {len(Vh)} clips (techo humano)',hum45)):
    out.append(f'\n=== {nom}\n'+pd.DataFrame(R).T.round(2).to_string())
txt=__doc__+'\nColumnas: F1_ventana; duración en s por video (ref = anotador 1, media; sesgo = otro - anotador 1; EAM = error absoluto medio; CCC = concordancia de Lin);\n'\
 'episodios por video (ref, otro, CCC del conteo; P/R/F1 de episodios emparejados con IoU>=0,5); presencia en el video (proporción de videos con la conducta según anotador 1,\n'\
 'acuerdo, sensibilidad y especificidad de presencia). Modelo: promedio de 4 semillas. Tiempo etiquetado por video: mediana 60 s (15-232 s).\n'+''.join(out)
open('resultados_niveles.txt','w').write(txt); print(txt)
# para el sitio: tablas y secuencias por video (semilla 0) para etogramas
joblib.dump(dict(mod68=mod68,mod45=mod45,hum45=hum45,mod={v:MOD[0,v] for v in V},ref={v:B['y'][v] for v in V},start={v:E['start'][v] for v in V},
                 rat={v:B['rat'][v] for v in V},hum=HUM),'res_niveles.joblib')
