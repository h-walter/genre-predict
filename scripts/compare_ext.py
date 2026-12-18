"""Ours vs Discogs-EffNet vs the Beatport EDM classifier on one DJ's tagged tracks (eval_tracks.csv).
Same tracks, same artist-held-out folds, same classifier on each model's features; plus Discogs-EffNet as it comes."""
import warnings; warnings.filterwarnings('ignore')
import os,json,numpy as np,pandas as pd
from sklearn.model_selection import StratifiedGroupKFold; from sklearn.preprocessing import StandardScaler; from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score as bal
t=pd.read_csv('eval_tracks.csv'); G=np.array(sorted(t.genre.unique())); y=np.searchsorted(G,t.genre.values)
def load(npz,*keys):
    z=np.load(npz,allow_pickle=True); i={f:k for k,f in enumerate(z['files'])}; ix=[i[f] for f in t.file]; return [z[k][ix] for k in keys]
o=[]
for npz in('emb/mine_sections.npz','emb/rb_sections.npz'):
    z=np.load(npz); o+=list(zip(z['files'],z['BE'],z['R']))
od={f:(e,r) for f,e,r in o}; OE=np.stack([od[f][0] for f in t.file]); OR=np.stack([od[f][1] for f in t.file])
DE,DP=load('emb/discogs.npz','E','P'); X={'Ours (fine-tuned CLAP + rhythm)':np.c_[OE,OR],'Discogs-EffNet features':DE,'Discogs-EffNet 400 style scores':DP}
if os.path.exists('emb/edm.npz'): EE,EP=load('emb/edm.npz','E','P'); X['Beatport EDM classifier features']=np.c_[EE,EP]; X['Ours + Discogs-EffNet']=np.c_[OE,OR,DE]
def lr(a,b,c): s=StandardScaler().fit(a); return LogisticRegression(C=.05,max_iter=3000,class_weight='balanced').fit(s.transform(a),b).predict_proba(s.transform(c))
print(len(t),'tracks,',len(G),'genres, chance',f'{1/len(G):.0%}\n')
print(f'{"Retrained on your genres":36} right  balanced')
best=None
for k,x in X.items():
    r=[]
    for seed in range(3):
        P=np.zeros((len(t),len(G)))
        for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(x,y,t.artist): P[te]=lr(x[tr],y[tr],x[te])
        r.append((np.mean(P.argmax(1)==y),bal(y,P.argmax(1))))
        if seed==0: per=P.argmax(1)
    r=np.array(r); print(f'{k:36} {r[:,0].mean():.1%}  {r[:,1].mean():.1%}  (+/-{r[:,0].std():.1%})')
    if best is None or r[:,0].mean()>best[0]: best=(r[:,0].mean(),k,per)
C=json.load(open('ext/discogs/genre_discogs400-discogs-effnet-1.json'))['classes']
MAP={'Ghettotech':['Ghetto','Ghetto House'],'Hard House':['Hard House'],'Hard Techno':['Hard Techno'],'Hardstyle':['Hardstyle'],'House':['House'],'Tech House':['Tech House'],'Techno':['Techno'],'Trance':['Trance']}
S=np.stack([DP[:,[C.index('Electronic---'+s) for s in MAP[g]]].max(1) for g in G],1); p=S.argmax(1)
print(f'\nAs it comes: Discogs-EffNet, best of your 8 styles  {np.mean(p==y):.1%}  {bal(y,p):.1%}')
print('  its overall top style per genre:'); top=np.array([C[i].split('---')[-1] for i in DP.argmax(1)])
for j,g in enumerate(G): m=y==j; print(f'   {g:12} 8-way right {np.mean(p[m]==j):.0%}  top styles',dict(pd.Series(top[m]).value_counts().head(3)))
if 'EP' in dir():
    E=np.load('emb/edm.npz',allow_pickle=True)['G']; te=E[EP.argmax(1)]; print('\nBeatport classifier as it comes (its 30 genres):')
    for j,g in enumerate(G): m=y==j; print(f'   {g:12}',dict(pd.Series(te[m]).value_counts().head(3)))
print('\nper genre, best retrained:',best[1])
for j,g in enumerate(G): m=y==j; print(f'   {g:12}{m.sum():4} right {np.mean(best[2][m]==j):.0%}')
