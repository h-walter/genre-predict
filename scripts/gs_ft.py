"""Score fine-tuned model, frozen head and their blend on Beatport. usage: gs_ft.py model.pt [final]"""
import warnings; warnings.filterwarnings('ignore')
import sys,os,zlib,numpy as np,pandas as pd,torch; sys.path.insert(0,'scripts'); from tree import *; from droptest import BP
from transformers import ClapAudioModelWithProjection
from sklearn.preprocessing import StandardScaler; from sklearn.linear_model import LogisticRegression
H=1 if 'final' in sys.argv else 0; ck=torch.load(sys.argv[1],weights_only=True); G=np.array(ck['genres']); z=np.load('gs/mels.npz'); i=z['i']; lab=dict(pd.read_csv('gs/clips.csv').values); fs=z['files']
L=np.array([lab[f] for f in fs]); half=np.array([zlib.crc32(os.path.basename(f).encode())%2 for f in fs])==H; use=np.array([l in BP for l in L])&half
R=(z['R']-np.array(ck['rhythm_mean'],np.float32))/np.array(ck['rhythm_std'],np.float32); R=R.astype(np.float32)
class Net(torch.nn.Module):
    def __init__(s): super().__init__(); s.enc=ClapAudioModelWithProjection.from_pretrained('models/clap_small').audio_model; s.r=torch.nn.Sequential(torch.nn.Linear(R.shape[1],64),torch.nn.GELU()); s.head=torch.nn.Sequential(torch.nn.Dropout(.4),torch.nn.Linear(832,len(G)))
    def forward(s,x,r): return s.head(torch.cat([s.enc(input_features=x,is_longer=torch.zeros(len(x),1,dtype=torch.bool,device=x.device)).pooler_output,s.r(r)],1))
n=Net(); n.load_state_dict(ck['state']); n=n.float().eval().to('mps'); M=z['M']; O=[]
with torch.no_grad():
    for k in range(0,len(M),64): O.append(n(torch.from_numpy(M[k:k+64].astype(np.float32))[:,None].to('mps'),torch.from_numpy(R[i[k:k+64]]).to('mps')).softmax(1).cpu().numpy())
O=np.concatenate(O); PF=np.stack([O[i==k].mean(0) for k in range(len(fs))])
c=pd.read_csv('clips.csv',dtype=str,keep_default_na=False).drop_duplicates('file').set_index('file'); e=np.load('emb/full.npz'); c=c.loc[e['files']]; rz=np.load('emb/rhythm.npz'); rd=dict(zip(rz['files'],rz['X'])); A=np.c_[e['X'].mean(1),np.array([rd[f] for f in c.index])]
X=np.load('gs/emb.npz')['X']; T=np.c_[np.stack([X[i==k].mean(0) for k in range(len(fs))]),z['R']]; s=StandardScaler().fit(A); clf=LogisticRegression(C=.01,max_iter=2000).fit(s.transform(A),c.genre.values); PH=clf.predict_proba(s.transform(T)); assert list(clf.classes_)==list(G)
SUB={'deep-house':'Deep House','tech-house':'Tech House','trance':'Trance','psy-trance':'Psytrance','techno':'Techno','house':'House','minimal':'Minimal','dubstep':'Dubstep','breaks':'Breakbeat','drum-and-bass':'Drum & Bass'}
def sc(n,P,v=0):
    Q,B=roll(P,G); ok=np.array([B[q.argmax()] in BP[l] for q,l in zip(Q[use],L[use])]); cf=Q[use].max(1); o=np.argsort(-cf); acc=np.cumsum(ok[o])/np.arange(1,len(o)+1); f=lambda t:(lambda h:(h[-1]+1 if len(h) else 0))(np.where(acc>=t)[0]); k=f(.85); k9=f(.9)
    t3=np.mean([bool(set(B[np.argsort(-q)[:3]])&set(BP[l])) for q,l in zip(Q[use],L[use])]); su=use&np.isin(L,list(SUB)); sub=np.mean(G[P[su].argmax(1)]==np.array([SUB[l] for l in L[su]]))
    print(f'{n:16} broad {ok.mean():.1%} top3 {t3:.1%} | 85% right on {k/len(o):.0%} (cut {cf[o[k-1]]:.2f}) 90% on {k9/len(o):.0%} (cut {cf[o[k9-1]]:.2f}) | subgenre {sub:.1%}')
    if v:
        p=B[Q[use].argmax(1)]
        for g in sorted(set(L[use])): m=L[use]==g; print(f'   {g:22}{m.sum():4} {ok[m].mean():.0%}  ',dict(pd.Series(p[m]).value_counts().head(3)))
print(use.sum(),'tracks','FINAL half' if H else 'choice half')
if H: w=.5; sc('blend',w*PF+(1-w)*PH,1); sc('fine-tuned',PF); sc('frozen',PH)
else: sc('frozen',PH); sc('fine-tuned',PF); [sc(f'blend {w}',w*PF+(1-w)*PH,w==.5) for w in(.3,.5,.7)]
