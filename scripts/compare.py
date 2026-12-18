"""Compare feature sets and classifiers on identical artist-held-out folds."""
import warnings; warnings.filterwarnings('ignore')
import sys,numpy as np,pandas as pd,torch
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score as bal
c=pd.read_csv('clips.csv',dtype=str,keep_default_na=False).drop_duplicates('file').set_index('file')
Z=[np.load(f'emb/{n}.npz') for n in('small','rhythm')]; D=[dict(zip(z['files'],z['X'])) for z in Z]; F=[f for f in c.index if all(f in d for d in D)]
C=np.array([D[0][f] for f in F]); R=np.array([D[1][f] for f in F]); c=c.loc[F]; y=c.genre.values; G=np.array(sorted(set(y))); Y=np.searchsorted(G,y)
m=C.mean(1); sets={'rhythm only':R,'clap':m,'clap+rhythm':np.c_[m,R],'clap mean+std+rhythm':np.c_[m,C.std(1),R]}
print(len(F),'clips',c.artist.nunique(),'artists',len(G),'genres')
def lr(a,b,ya,C_,cw): return LogisticRegression(C=C_,max_iter=1500,class_weight=cw).fit(a,ya).predict_proba(b)
def mlp(a,b,ya,seeds=3):
    out=0; n=np.bincount(ya,minlength=len(G)); w=torch.tensor((n.mean()/np.maximum(n,1))**.5,dtype=torch.float32)
    A=torch.tensor(a,dtype=torch.float32); T=torch.tensor(ya); Bt=torch.tensor(b,dtype=torch.float32)
    for s in range(seeds):
        torch.manual_seed(s); net=torch.nn.Sequential(torch.nn.Dropout(.3),torch.nn.Linear(a.shape[1],256),torch.nn.GELU(),torch.nn.Dropout(.5),torch.nn.Linear(256,len(G)))
        opt=torch.optim.AdamW(net.parameters(),1e-3,weight_decay=.05); E=40; sch=torch.optim.lr_scheduler.OneCycleLR(opt,3e-3,total_steps=E*(len(A)//128+1))
        for _ in range(E):
            net.train()
            for i in torch.randperm(len(A)).split(128):
                lam=np.random.beta(.4,.4); j=i[torch.randperm(len(i))]; o=net(lam*A[i]+(1-lam)*A[j]); ce=lambda t:torch.nn.functional.cross_entropy(o,t,weight=w,label_smoothing=.1)
                l=lam*ce(T[i])+(1-lam)*ce(T[j]); opt.zero_grad(); l.backward(); opt.step(); sch.step()
        net.eval()
        with torch.no_grad(): out=out+net(Bt).softmax(1).numpy()
    return out/seeds
folds=list(StratifiedGroupKFold(5,shuffle=True,random_state=1).split(m,y,c.artist))
def run(name,X,fn):
    P=np.zeros((len(y),len(G)))
    for tr,te in folds: s=StandardScaler().fit(X[tr]); P[te]=fn(s.transform(X[tr]),s.transform(X[te]),Y[tr])
    p=P.argmax(1); t3=(np.argsort(-P,1)[:,:3]==Y[:,None]).any(1); print(f'{name:38} top1 {np.mean(p==Y):.3f} balanced {bal(Y,p):.3f} top3 {t3.mean():.3f}',flush=True); return P
for n,X in sets.items():
    run(n+' / logistic',X,lambda a,b,t:lr(a,b,t,.01,None)); P=run(n+' / small net',X,mlp)
np.savez('emb/oof.npz',files=np.array(F),P=P,G=G)
