"""Frozen CLAP + head trained on all clips, scored on the Beatport CHOICE half only."""
import warnings; warnings.filterwarnings('ignore')
import sys,os,zlib,numpy as np,pandas as pd,torch; sys.path.insert(0,'scripts'); from tree import *; from droptest import BP
from sklearn.preprocessing import StandardScaler; from sklearn.linear_model import LogisticRegression
half=lambda f:zlib.crc32(os.path.basename(f).encode())%2   # 0 = choice half, 1 = final half, not looked at here
z=np.load('gs/mels.npz'); lab=dict(pd.read_csv('gs/clips.csv').values); E='gs/emb.npz'
if not os.path.exists(E):
    from transformers import ClapAudioModelWithProjection
    m=ClapAudioModelWithProjection.from_pretrained('models/clap_small').eval().to('mps'); M=z['M']; X=[]
    with torch.no_grad():
        for k in range(0,len(M),64): x=torch.from_numpy(M[k:k+64].astype(np.float32))[:,None].to('mps'); X.append(m(input_features=x,is_longer=torch.zeros(len(x),1,dtype=torch.bool,device='mps')).audio_embeds.float().cpu().numpy())
    np.savez(E,X=np.concatenate(X))
X=np.load(E)['X']; i=z['i']; R=z['R']; T=np.stack([X[i==k].mean(0) for k in range(len(z['files']))])
L=np.array([lab[f] for f in z['files']]); use=np.array([l in BP and half(f)==0 for l,f in zip(L,z['files'])])
c=pd.read_csv('clips.csv',dtype=str,keep_default_na=False).drop_duplicates('file').set_index('file'); e=np.load('emb/full.npz'); c=c.loc[e['files']]; rz=np.load('emb/rhythm.npz'); rd=dict(zip(rz['files'],rz['X'])); RR=np.array([rd[f] for f in c.index]); A=e['X'].mean(1)
def go(n,mask,rh,C=.01):
    a,b=(np.c_[A,RR],np.c_[T,R]) if rh else (A,T); s=StandardScaler().fit(a[mask]); clf=LogisticRegression(C=C,max_iter=2000).fit(s.transform(a[mask]),c.genre.values[mask]); Q,B=roll(clf.predict_proba(s.transform(b[use])),clf.classes_)
    ok=np.array([B[q.argmax()] in BP[l] for q,l in zip(Q,L[use])]); o=np.argsort(-Q.max(1)); acc=np.cumsum(ok[o])/np.arange(1,len(o)+1); h=np.where(acc>=.85)[0]; print(f'{n:44} {mask.sum():6} clips  right {ok.mean():.1%}  85% right on {(h[-1]+1 if len(h) else 0)/len(o):.0%}',flush=True); return ok
al=np.ones(len(c),bool); dance=c.genre.map(PARENT).isin(['House','Techno','Trance','Drum & Bass','Bass / Breaks','Hardcore']).values
print(use.sum(),'choice tracks'); go('everything',al,0); ok=go('everything + tempo',al,1)
for s in('fma','ia','jam'): go(f'without {s} dance clips + tempo',~(dance&(c.source==s).values),1)
for g in sorted(set(L[use])): m=L[use]==g; print(f'   {g:22}{m.sum():4} {ok[m].mean():.0%}')
