from ronda2 import *
from sklearn.metrics import roc_auc_score
SN='area solidez compacidad rect_largo rect_ancho elip_mayor elip_menor grosor brillo mov_pix frac_mov mov_borde'.split()
for d in D:
    s=np.load(f"silueta/{d['id']}.npy"); s=pd.DataFrame(s).interpolate().bfill().ffill().values
    med=np.nanmedian(s[:,[0,3,4,5,6,7,8]],0); s[:,[0,3,4,5,6,7,8]]/=med   # relativo a la mediana del video (tamaño/cámara)
    s=np.c_[s,s[:,4]/s[:,3],s[:,6]/s[:,5],np.log1p(s[:,9:11])]; s=s[:max(d['start'])+45+301]
    d['P']=np.c_[tuple(np.c_[agg(s,d['start'],w)] for w in (45,151,451))].astype('f4')
y=cat(D,'y'); Pp=cat(D,'P'); nm=SN+['ancho/largo','elip_men/may','log_mov','log_frac']
if __name__=='__main__':
  for a,c in ((4,2),(1,2)):
      m=np.isin(y,[a,c]); au={n:round(roc_auc_score(y[m]==a,Pp[m,i]),2) for i,n in enumerate(nm)}
      print('AUC',CL[a],'vs',CL[c],'(ventana 45, media)',au,flush=True)
  A=[d for d in D if not d['test']]; T=[d for d in D if d['test']]
  for n,k in [('ronda1',['H','C']),('+silueta',['H','C','P']),('+silueta+quietud',['H','C','P','Q'])]:
      p,h=logo(D,k,'bal',seeds=(0,)); show(n+' SEL51 suav',A,p); show(n+' SEL51 HMM',A,h); show(n+' CONF17 suav',T,p); show(n+' CONF17 HMM',T,h); show(n+' TODOS68 HMM',D,h)
