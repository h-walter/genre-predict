"""Is asking about the least-sure tracks first better than tagging tracks at random? Simulated on a DJ's tags.
usage: ask_sim.py tags.csv sections.npz[,more.npz]"""
import warnings; warnings.filterwarnings('ignore')
import sys,numpy as np; sys.path.insert(0,'scripts'); from personal import load,tags
from sklearn.preprocessing import StandardScaler; from sklearn.linear_model import LogisticRegression; from sklearn.model_selection import StratifiedGroupKFold
T=load(sys.argv[2].split(',')); t=tags(sys.argv[1].split(',')); t=t[t.index.isin(T)&(t.genre!='')]
X=np.stack([T[k][1].mean(0) for k in t.index]); y=t.genre.values; G=np.unique(y); STEP=10; SIZES=range(16,231,STEP)
def fit(i):
    s=StandardScaler().fit(X[i]); m=LogisticRegression(C=.05,max_iter=2000,class_weight='balanced').fit(s.transform(X[i]),y[i]); return lambda j:m.predict_proba(s.transform(X[j]))
res={'random':[],'least sure':[]}
for seed in range(10):
    rng=np.random.default_rng(seed); tr,te=next(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(X,y,t.artist.values))
    start=np.concatenate([rng.choice(tr[y[tr]==g],2,replace=False) for g in G])   # the DJ tags two of each genre to begin
    for how in res:
        got=list(start); acc=[]
        for n in SIZES:
            while len(got)<n:
                pool=np.setdiff1d(tr,got)
                if not len(pool): break
                if how=='random': got+=list(rng.choice(pool,min(STEP,n-len(got)),replace=False))
                else: got+=list(pool[np.argsort(fit(got)(pool).max(1))[:n-len(got)]])
            acc.append(np.mean(G[fit(got)(te).argmax(1)]==y[te]))
        res[how].append(acc)
print('tagged tracks | random | least sure first')
for k,n in enumerate(SIZES): print(f'{n:13} | {np.mean([a[k] for a in res["random"]]):6.1%} | {np.mean([a[k] for a in res["least sure"]]):6.1%}')
