"""What would raise accuracy? Learning curves (public set -> Beatport; a DJ's tags), top-3, per-section training."""
import warnings; warnings.filterwarnings('ignore')
import sys,os,zlib,numpy as np,pandas as pd; sys.path.insert(0,'scripts'); from tree import roll; from droptest import BP
from sklearn.model_selection import StratifiedGroupKFold; from sklearn.preprocessing import StandardScaler; from sklearn.linear_model import LogisticRegression
rng=np.random.default_rng(0)
def lr(a,b,C=.01): s=StandardScaler().fit(a); m=LogisticRegression(C=C,max_iter=2000,class_weight='balanced').fit(s.transform(a),b); return lambda x:m.predict_proba(s.transform(x)),m.classes_
# 1. public set -> Beatport (frozen CLAP + rhythm, as gs_ft.py's frozen head)
c=pd.read_csv('clips.csv',dtype=str,keep_default_na=False).drop_duplicates('file').set_index('file'); e=np.load('emb/full.npz'); c=c.loc[e['files']]
rz=np.load('emb/rhythm.npz'); rd=dict(zip(rz['files'],rz['X'])); A=np.c_[e['X'].mean(1),np.array([rd[f] for f in c.index])]; Y=c.genre.values; art=c.artist.values
z=np.load('gs/mels.npz'); i=z['i']; fs=z['files']; lab=dict(pd.read_csv('gs/clips.csv').values); L=np.array([lab[f] for f in fs]); X=np.load('gs/emb.npz')['X']
T=np.c_[np.stack([X[i==k].mean(0) for k in range(len(fs))]),z['R']]; use=np.array([l in BP for l in L])
print('1. Public training set -> Beatport, broad genre right (frozen encoder)')
arts=np.unique(art)
for frac in(.1,.25,.5,1):
    r=[]
    for s in range(3 if frac<1 else 1):
        keep=np.isin(art,rng.choice(arts,int(len(arts)*frac),replace=False)); f,G=lr(A[keep],Y[keep]); Q,B=roll(f(T),G)
        r.append(np.mean([B[q.argmax()] in BP[l] for q,l in zip(Q[use],L[use])]))
    print(f'   {frac:4.0%} of artists ({keep.sum():5} clips): {np.mean(r):.1%}')
# 2. a DJ's tags: learning curve, top-3, per-section training
t=pd.read_csv('eval_tracks.csv'); G2=np.array(sorted(t.genre.unique())); y=np.searchsorted(G2,t.genre.values)
od={};secs={}
for npz in('emb/mine_sections.npz','emb/rb_sections.npz'):
    q=np.load(npz); off=np.r_[0,np.cumsum(q['ST'])]
    for k,f in enumerate(q['files']): od[f]=np.r_[q['BE'][k],q['R'][k]]; secs[f]=(q['SE'][off[k]:off[k+1]],q['R'][k])
F=np.stack([od[f] for f in t.file])
print('\n2. Your tags (289 tracks, 8 genres): accuracy vs training tracks per genre')
for frac in(.25,.5,.75,1):
    r=[];r3=[]
    for s in range(3):
        P=np.zeros((len(t),len(G2)))
        for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=s).split(F,y,t.artist):
            tr=rng.choice(tr,int(len(tr)*frac),replace=False); f,_=lr(F[tr],y[tr],.05); P[te]=f(F[te])
        r.append(np.mean(P.argmax(1)==y)); r3.append(np.mean((np.argsort(-P,1)[:,:3]==y[:,None]).any(1)))
    print(f'   {frac:4.0%} (~{int(len(t)*.8*frac/8):3} a genre): right {np.mean(r):.1%}, in top 3 {np.mean(r3):.1%}')
print('\n3. Train on every 8-bar section, average the answers per track')
r=[]
for s in range(3):
    P=np.zeros((len(t),len(G2)))
    for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=s).split(F,y,t.artist):
        Xs=np.concatenate([np.c_[secs[t.file[k]][0],np.tile(secs[t.file[k]][1],(len(secs[t.file[k]][0]),1))] for k in tr]); ys=np.concatenate([[y[k]]*len(secs[t.file[k]][0]) for k in tr])
        f,_=lr(Xs,ys,.01)
        for k in te: P[k]=f(np.c_[secs[t.file[k]][0],np.tile(secs[t.file[k]][1],(len(secs[t.file[k]][0]),1))]).mean(0)
    r.append(np.mean(P.argmax(1)==y))
print(f'   right {np.mean(r):.1%}  (one example per track: 29.0 %)')
