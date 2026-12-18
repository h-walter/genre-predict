"""Score held-out predictions at both levels. usage: score.py oof.npz [labels.csv]"""
import sys,numpy as np,pandas as pd
sys.path.insert(0,'scripts'); from tree import TREE,PARENT,roll
z=np.load(sys.argv[1]); P,G=z['P'],z['G']; c=pd.read_csv(sys.argv[2] if len(sys.argv)>2 else 'clips.csv',dtype=str,keep_default_na=False).drop_duplicates('file').set_index('file')
y=c.genre.loc[z['files']].values; yb=np.array([PARENT[g] for g in y]); Q,B=roll(P,G); assert np.allclose(Q.sum(1),P.sum(1),atol=1e-3)
pb=B[Q.argmax(1)]; p=G[P.argmax(1)]
def line(n,ok,conf):
    print(f'{n}: right {ok.mean():.1%}'); o=np.argsort(-conf); acc=np.cumsum(ok[o])/np.arange(1,len(o)+1)
    for t in(.8,.85,.9):
        k=np.where(acc>=t)[0]; k=k[-1]+1 if len(k) else 0; print(f'   {t:.0%} right on {k/len(o):.0%} of tracks (cut-off {conf[o[k-1]] if k else 1:.2f})')
print(len(y),'clips'); line('BROAD',pb==yb,Q.max(1)); print(f'   top3 {np.mean([yb[i] in B[np.argsort(-Q[i])[:3]] for i in range(len(y))]):.1%}')
line('GRANULAR',p==y,P.max(1)); print(f'   top3 {np.mean([y[i] in G[np.argsort(-P[i])[:3]] for i in range(len(y))]):.1%}')
E=np.isin(yb,['House','Techno','Trance','Drum & Bass','Bass / Breaks','Hardcore']); line('BROAD, dance music only',(pb==yb)[E],Q.max(1)[E])
for b in B:
    m=yb==b; w=pd.Series(pb[m&(pb!=b)]).value_counts().head(4); print(f'{b:20} n={m.sum():5} found {np.mean(pb[m]==b):.0%} correct-when-said {np.mean(yb[pb==b]==b):.0%}  mistaken for: '+', '.join(f'{k} {v/m.sum():.0%}' for k,v in w.items()))
