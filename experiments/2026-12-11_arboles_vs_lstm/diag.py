import os,re,glob,subprocess,json
import numpy as np,pandas as pd
from collections import Counter
B='/home/m/Dropbox/Projects/CIN-2/'; R='/home/m/Dropbox/Projects/automated_rat_behavior_classification/scripts/'
def cl(n): return re.sub(r"dlc.*","",n.lower()).replace(" ","").replace("-","").replace("_","")
def ids(p): return {cl(l.strip()) for l in open(R+p,encoding='utf-8') if l.strip()}
tr,te=ids('train_videos.txt'),ids('test_videos.txt')
lab={cl(os.path.splitext(os.path.basename(f))[0]):f for f in glob.glob(B+'labels/*.csv')}
dlc={cl(os.path.basename(f)):f for f in glob.glob(B+'videos/*_filtered.csv')}
mp4={cl(os.path.basename(f)[:-4]):f for f in glob.glob(B+'videos/*.mp4')}
print('splits sin label',sorted((tr|te)-set(lab)),'sin dlc',sorted((tr|te)-set(dlc)))
print('labels fuera de split',sorted(set(lab)-tr-te),'dlc fuera',sorted(set(dlc)-tr-te))
rows=[]
for k in sorted(set(lab)|set(dlc)):
    r=dict(id=k,split='train' if k in tr else 'test' if k in te else '-')
    if k in mp4:
        j=json.loads(subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=r_frame_rate,avg_frame_rate,nb_frames,duration,width,height','-of','json',mp4[k]],capture_output=True,text=True).stdout)['streams'][0]
        a,b=j['avg_frame_rate'].split('/'); r.update(fps=round(int(a)/int(b),3),nf=int(j.get('nb_frames',0)),dur=float(j['duration']),wh=f"{j['width']}x{j['height']}")
    if k in dlc:
        d=pd.read_csv(dlc[k],header=[0,1,2]); d.columns=['_'.join(c) for c in d.columns]
        L=d[[c for c in d if 'likelihood' in c]].apply(pd.to_numeric,errors='coerce'); r.update(ndlc=len(d),lowlik=round(float((L<.6).mean().mean()),3))
    if k in lab:
        try:x=pd.read_csv(lab[k],sep=';')
        except UnicodeDecodeError:x=pd.read_csv(lab[k],sep=';',encoding='latin-1')
        x=x.dropna(axis=1,how='all').dropna(subset=[x.columns[0]])
        t=np.array([float(str(v).replace(',','.')) for v in x.iloc[:,0]]); dt=np.diff(t)
        r.update(t0=t[0],tend=t[-1],dtmed=round(np.median(dt),3),dtmax=dt.max(),nonmono=int((dt<=0).sum()),labs=dict(Counter(x.iloc[:,1].astype(str).str.strip())))
    rows.append(r)
D=pd.DataFrame(rows); D.to_pickle(os.path.dirname(os.path.abspath(__file__))+'/diag.pkl')
pd.set_option('display.width',250,'display.max_rows',200,'display.max_columns',30)
print(D.drop(columns='labs').to_string())
print(Counter(sum((list(d) for d in D.labs.dropna()),[])))
rat=lambda k:re.match(r'(\d\d)',k).group(1); ses=lambda k:re.sub(r'clip.*','',k)
print('ratas train',sorted({rat(k) for k in tr}),'test',sorted({rat(k) for k in te}))
print('sesiones test tambien en train:',len({ses(k) for k in te}&{ses(k) for k in tr}),'de',len({ses(k) for k in te}))
print({s:sum(ses(k)==s for k in tr|te) for s in sorted({ses(k) for k in tr|te})})
