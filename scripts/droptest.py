"""Does listening around the drop beat listening everywhere? Same model, same Beatport tracks, different windows."""
import warnings; warnings.filterwarnings('ignore')
import sys,numpy as np,pandas as pd; sys.path.insert(0,'scripts'); from tree import *
from sklearn.preprocessing import StandardScaler; from sklearn.linear_model import LogisticRegression
BP={'drum-and-bass':['Drum & Bass'],'dubstep':['Bass / Breaks'],'breaks':['Bass / Breaks'],'glitch-hop':['Bass / Breaks','Hip Hop'],'trance':['Trance'],'psy-trance':['Trance'],'techno':['Techno'],'minimal':['Techno','House'],
 'deep-house':['House'],'house':['House'],'tech-house':['House'],'progressive-house':['House'],'electro-house':['House'],'hardcore-hard-techno':['Hardcore','Techno'],'hard-dance':['Hardcore','Trance'],'hip-hop':['Hip Hop'],'reggae-dub':['Reggae / Dub'],'funk-r-and-b':['Disco / Funk / Soul'],'funk-r&b':['Disco / Funk / Soul'],'pop-rock':['Pop','Rock / Blues'],'chill-out':['Ambient / Downtempo'],'indie-dance-nu-disco':['Disco / Funk / Soul','House']}
if __name__=='__main__':
    c=pd.read_csv('clips.csv',dtype=str,keep_default_na=False).drop_duplicates('file').set_index('file'); z=np.load('emb/small.npz'); X=z['X']; y=c.genre.loc[z['files']].values
    s=StandardScaler().fit(X.mean(1)); clf=LogisticRegression(C=.01,max_iter=1500).fit(s.transform(X.reshape(-1,512)),np.repeat(y,3)); G=clf.classes_
    w=np.load('gs/windows.npz'); lab=dict(pd.read_csv('gs/clips.csv').values); P,B=roll(clf.predict_proba(s.transform(w['X'])),G); lp=np.log(P+1e-6)
    L=[lab[f] for f in w['files']]; use=[k for k,g in enumerate(L) if g in BP]; res={}
    def add(n,k,ix): 
        q=np.exp(lp[ix].mean(0)); res.setdefault(n,[]).append((k,q/q.sum()))
    for k in use:
        ix=np.where(w['i']==k)[0]; t=w['t'][ix]; b=w['bass'][k]; b=b[~np.isnan(b)]; r=w['rms'][k]; r=r[~np.isnan(r)]
        wb=np.array([b[int(a*2):int(a*2)+20].mean() for a in t]); wr=np.array([r[int(a*2):int(a*2)+20].mean() for a in t])
        j=np.array([b[d:d+16].mean()-b[d-16:d].mean() for d in range(16,len(b)-20)]); d=(16+j.argmax())/2   # biggest 8 s bass jump
        near=lambda x:ix[np.abs(t-x).argmin()]
        add('blind 30 s',k,ix[(t>=.4*t[-1]-1)][:5]); add('3 windows spread out',k,ix[np.linspace(0,len(ix)-1,3).astype(int)]); add('whole clip',k,ix)
        add('3 loudest windows',k,ix[np.argsort(-wr)[:3]]); add('3 bassiest windows',k,ix[np.argsort(-wb)[:3]])
        add('drop: before + after',k,[near(d-10),near(d)]); add('drop: after only',k,[near(d),near(d+5)]); add('drop: before only',k,[near(d-10)]); add('drop: straddling',k,[near(d-5)])
        add('whole clip minus quietest third',k,ix[np.argsort(-wb)[:max(1,len(ix)*2//3)]])
    big=np.array([0]); ok={}
    for n,v in res.items():
        g=np.array([L[k] for k,_ in v]); Q=np.array([q for _,q in v]); ok[n]=np.array([B[q.argmax()] in BP[x] for q,x in zip(Q,g)]); cf=Q.max(1); o=np.argsort(-cf); acc=np.cumsum(ok[n][o])/np.arange(1,len(o)+1); h=np.where(acc>=.85)[0]
        print(f'{n:34} right {ok[n].mean():.1%}   85% right on {(h[-1]+1 if len(h) else 0)/len(o):.0%}')
    base=ok['whole clip']; rng=np.random.default_rng(0)
    for n in ok:
        bs=[(ok[n][i].mean()-base[i].mean()) for i in (rng.integers(0,len(base),len(base)) for _ in range(2000))]; print(f'  vs whole clip: {n:32} {ok[n].mean()-base.mean():+.1%}  95% range {np.percentile(bs,2.5):+.1%} to {np.percentile(bs,97.5):+.1%}')
    print(pd.DataFrame({'g':[L[k] for k in use],'whole':ok['whole clip'],'drop':ok['drop: after only'],'bass':ok['3 bassiest windows']}).groupby('g').agg(['mean']).round(2).assign(n=pd.Series([L[k] for k in use]).value_counts()).to_string())
