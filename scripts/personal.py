"""A DJ's own genres, learned from the tracks they have tagged. Retrains from scratch on each run (seconds), so a correction is
just an edited tag and a rerun.
usage: personal.py out.csv tags.csv[,tags2.csv] sections.npz[,more.npz]
  tags.csv: file,genre (empty genre = untagged). sections.npz: from sections.py.
  Writes three suggestions for every untagged track, least sure first: those are the ones worth asking about.
  EVAL=1 instead scores it on the tagged tracks, holding out whole artists."""
import warnings; warnings.filterwarnings('ignore')
import sys,os,time,numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler; from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
MIN=5   # a genre needs this many tagged tracks to be learned

def load(npzs):
    """per track (by file name): its 8-bar sections' features, each the section embedding + the track's rhythm features (the shared model's scores didn't help: 29.5 % vs 30.8 %)"""
    T={}
    for p in npzs:
        q=np.load(p); off=np.r_[0,np.cumsum(q['ST'])]
        for k,f in enumerate(q['files']):
            T.setdefault(os.path.basename(f),(f,np.c_[q['SE'][off[k]:off[k+1]],np.tile(q['R'][k],(q['ST'][k],1))]))
    return T

def fit(X,y):
    """X: list of per-track section arrays. One example per section; a track's answer is its sections' average."""
    Xs=np.concatenate(X); ys=np.repeat(y,[len(x) for x in X]); s=StandardScaler().fit(Xs)
    m=LogisticRegression(C=.01,max_iter=1000,class_weight='balanced').fit(s.transform(Xs),ys)
    return lambda X:np.stack([m.predict_proba(s.transform(x)).mean(0) for x in X]),m.classes_

def tags(paths):
    t=pd.concat([pd.read_csv(p,dtype=str,keep_default_na=False) for p in paths]); t['k']=t.file.map(os.path.basename)
    # a tag anywhere wins over an empty one
    return t.sort_values('genre',ascending=False).drop_duplicates('k').set_index('k')

if __name__=='__main__':
    out,tp,npz=sys.argv[1:4]; T=load(npz.split(',')); t=tags(tp.split(',')); t=t[t.index.isin(T)]
    n=t.genre[t.genre!=''].value_counts(); keep=n[n>=MIN].index; lab=t[t.genre.isin(keep)]
    print(f'{len(T)} tracks with sections; {len(lab)} tagged in {len(keep)} genres; too few to learn: {n[n<MIN].to_dict()}')
    X=[T[k][1] for k in lab.index]; y=lab.genre.values
    if os.environ.get('EVAL'):
        art=lab.artist.values if 'artist' in lab else lab.index.values; r=[];r3=[];rs=[];ns=[]
        for s in range(3):
            P=np.zeros((len(y),len(keep))); G=np.array(sorted(keep))
            for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=s).split(np.zeros(len(y)),y,art):
                f,G=fit([X[k] for k in tr],y[tr]); P[te]=f([X[k] for k in te])
            ok=G[P.argmax(1)]==y; sure=P.max(1)>=.5; rs.append(ok[sure].mean()); ns.append(sure.mean())
            r.append(np.mean(ok)); r3.append(np.mean([g in G[np.argsort(-p)[:3]] for p,g in zip(P,y)]))
        print(f'artists held out: right {np.mean(r):.1%}, in top 3 {np.mean(r3):.1%}; sure (>=.5) on {np.mean(ns):.0%}, right {np.mean(rs):.1%} of those'); sys.exit()
    t0=time.time(); f,G=fit(X,y); print(f'trained in {time.time()-t0:.0f} s')
    todo=[k for k in T if k not in lab.index]; P=f([T[k][1] for k in todo]); o=np.argsort(-P,1)[:,:3]
    r=pd.DataFrame({'file':[T[k][0] for k in todo],**{f'{c}{i+1}':v for i in range(3) for c,v in(('genre',G[o[:,i]]),('p',P[np.arange(len(P)),o[:,i]].round(2)))}})
    r.sort_values('p1').to_csv(out,index=False); print(f'{len(r)} untagged tracks -> {out}, least sure first')
