"""Does song structure help? Compare blind windows, 8-bar sections, sections+layout, and a sequence model on a DJ's own tags, artists held out."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np,pandas as pd,torch
from sklearn.model_selection import StratifiedGroupKFold; from sklearn.preprocessing import StandardScaler; from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score as bal
import os,sys
# SRC=a.npz:a.csv,b.npz:b.csv  merges sources; a track (by file name) counts once, first source wins
SRC=[x.split(':') for x in os.environ.get('SRC','emb/mine_sections.npz:mine_tags.csv').split(',')]
parts=[];seen=set()
for npz,csvf in SRC:
    q=dict(np.load(npz)); off_=np.r_[0,np.cumsum(q['ST'])]; k=[i for i,f in enumerate(q['files']) if os.path.basename(f) not in seen]; seen|={os.path.basename(f) for f in q['files']}
    sec=np.concatenate([np.arange(off_[i],off_[i+1]) for i in k]); parts.append({**{n:q[n][k] for n in 'files ST BE BP R LAY'.split()},**{n:q[n][sec] for n in 'SE SP SF SK'.split()}})
z={n:np.concatenate([p[n] for p in parts]) for n in parts[0]}
T=pd.concat([pd.read_csv(c,dtype=str,keep_default_na=False) for _,c in SRC]).drop_duplicates('file').set_index('file')
files=z['files']; lab=np.array([T.genre.get(f,'') for f in files]); art=np.array([T.artist.get(f,'') or f for f in files])
vc=pd.Series(lab[lab!='']).value_counts(); keep=np.isin(lab,vc[vc>=12].index); print(dict(vc[vc>=12])); print(keep.sum(),'tracks used')
off=np.r_[0,np.cumsum(z['ST'])]; SE,SF,SK=z['SE'],z['SF'],z['SK']
DROP=np.isin(SK,[1,3]); BRK=np.isin(SK,[0,2,6])   # Up/Chorus vs Intro/Down/Outro
def seg(i,m): s=slice(off[i],off[i+1]); k=m[s]; return SE[s][k].mean(0) if k.any() else SE[s].mean(0)
def sfs(i): f=SF[off[i]:off[i+1]]; return np.r_[f.mean(0),f.std(0),f.min(0),f.max(0),np.abs(np.diff(f[:,0])).mean() if len(f)>1 else 0]
n=len(files); R=z['R']
X={'A current (blind windows)':np.c_[z['BE'],R],
   'A0 current model scores':np.c_[z['BP'],R],
   'B 8-bar sections':np.c_[np.stack([SE[off[i]:off[i+1]].mean(0) for i in range(n)]),R],
   'C sections + structure':np.c_[np.stack([SE[off[i]:off[i+1]].mean(0) for i in range(n)]),np.stack([seg(i,DROP) for i in range(n)]),np.stack([seg(i,BRK) for i in range(n)]),np.stack([sfs(i) for i in range(n)]),z['LAY'],R],
   'S structure only (no sound)':np.c_[np.stack([sfs(i) for i in range(n)]),z['LAY'],R[:,:108]]}
idx=np.where(keep)[0]; y=pd.factorize(lab[idx])[0]; G=np.unique(lab[idx]); y=np.searchsorted(G,lab[idx])
def lr(Xtr,ytr,Xte): s=StandardScaler().fit(Xtr); return LogisticRegression(C=.05,max_iter=3000,class_weight='balanced').fit(s.transform(Xtr),ytr).predict_proba(s.transform(Xte))
class Seq(torch.nn.Module):   # reads the sections in order: position, phrase kind, band levels, sound
    def __init__(s,d=64):
        super().__init__(); s.i=torch.nn.Linear(768+5+7+1,d); s.t=torch.nn.TransformerEncoder(torch.nn.TransformerEncoderLayer(d,4,128,.3,batch_first=True),1); s.o=torch.nn.Linear(d+z['LAY'].shape[1],len(G))
    def forward(s,x,m,l): h=s.t(s.i(x),src_key_padding_mask=~m); h=(h*m[...,None]).sum(1)/m.sum(1,keepdim=True); return s.o(torch.cat([h,l],1))
def seqin(ii,mu,sd,lm,ls):
    L=max(z['ST'][ii]); x=np.zeros((len(ii),L,781),np.float32); m=np.zeros((len(ii),L),bool)
    for j,i in enumerate(ii):
        s=slice(off[i],off[i+1]); k=off[i+1]-off[i]; x[j,:k,:768]=(SE[s]-mu)/sd; x[j,:k,768:773]=(SF[s]-SF[s].mean(0))/10; x[j,np.arange(k),773+SK[s]]=1; x[j,:k,780]=np.linspace(0,1,k); m[j,:k]=1
    return torch.from_numpy(x),torch.from_numpy(m),torch.from_numpy(((z['LAY'][ii]-lm)/ls).astype(np.float32))
def seq(tr,te):
    torch.manual_seed(0); a=np.concatenate([SE[off[i]:off[i+1]] for i in tr]); mu,sd=a.mean(0),a.std(0)+1e-6; lm,ls=z['LAY'][tr].mean(0),z['LAY'][tr].std(0)+1e-6
    net=Seq(); opt=torch.optim.AdamW(net.parameters(),1e-3,weight_decay=.1); Xtr=seqin(tr,mu,sd,lm,ls); yt=torch.from_numpy(np.searchsorted(G,lab[tr])); w=torch.tensor(1/np.bincount(yt,minlength=len(G)).clip(1),dtype=torch.float32)
    for e in range(60):
        net.train(); p=torch.randperm(len(tr))
        for k in range(0,len(tr),16):
            b=p[k:k+16]; drop=torch.rand(Xtr[1][b].shape)>.2   # hide some sections
            l=torch.nn.functional.cross_entropy(net(Xtr[0][b],Xtr[1][b]&(drop|~Xtr[1][b].any(1,keepdim=True)),Xtr[2][b]),yt[b],weight=w*len(G)/w.sum(),label_smoothing=.1); opt.zero_grad(); l.backward(); opt.step()
    net.eval()
    with torch.no_grad(): return net(*seqin(te,mu,sd,lm,ls)).softmax(1).numpy()
res={k:[] for k in list(X)+['D sections in order']}
for seed in range(3):
    P={k:np.zeros((len(idx),len(G))) for k in res}
    for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(idx,y,art[idx]):
        for k in X: P[k][te]=lr(X[k][idx[tr]],y[tr],X[k][idx[te]])
        P['D sections in order'][te]=seq(idx[tr],idx[te])
    for k in res: res[k].append((np.mean(P[k].argmax(1)==y),bal(y,P[k].argmax(1))))
    if seed==0: Pc=P
print(f'\n{"":30} right  balanced   (3 repeats of 5-fold, artists held out; chance {1/len(G):.0%})')
for k,v in res.items(): v=np.array(v); print(f'{k:30} {v[:,0].mean():.1%}  {v[:,1].mean():.1%}  (+/-{v[:,0].std():.1%})')
best=max(res,key=lambda k:np.mean([a for a,_ in res[k]])); print('\nper genre,',best)
p=Pc[best].argmax(1)
for j,g in enumerate(G): m=y==j; print(f'   {g:14}{m.sum():4} right {np.mean(p[m]==j):.0%}  ',dict(pd.Series(G[p[m]]).value_counts().head(3)))
