"""Fine-tune CLAP's audio encoder with whole artists held out. usage: finetune.py out.npz [folds=5] [epochs=8] [all]"""
import warnings; warnings.filterwarnings('ignore')
import sys,os,time,math,numpy as np,pandas as pd,torch,concurrent.futures as cf
from transformers import ClapAudioModelWithProjection
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score as bal
out=sys.argv[1]; NF=int(sys.argv[2]) if len(sys.argv)>2 else 5; E=int(sys.argv[3]) if len(sys.argv)>3 else 8; ALL='all' in sys.argv
D='mps'; BS=32; LAB=os.environ.get('LABELS','clips.csv')
c=pd.read_csv(LAB,dtype=str,keep_default_na=False).drop_duplicates('file'); mp=lambda f:'mels/'+os.path.basename(f)[:-5]+'.npy'
c=c[[os.path.exists(mp(f)) for f in c.file]].reset_index(drop=True); G=np.array(sorted(set(c.genre))); Y=np.searchsorted(G,c.genre.values)
rz=np.load('emb/rhythm.npz'); rd=dict(zip(rz['files'],rz['X'])); R=np.array([rd.get(f,np.full(rz['X'].shape[1],np.nan)) for f in c.file],np.float32); R=np.nan_to_num((R-np.nanmean(R,0))/(np.nanstd(R,0)+1e-6))
RM,RS=np.nanmean(rz['X'],0),np.nanstd(rz['X'],0)+1e-6
# BASS=1: train only on the two sections of each clip with the most bass (bands under ~160 Hz), as prediction does
BASS=os.environ.get('BASS')=='1'
if BASS:
    if not os.path.exists('emb/bass.npz'): np.savez('emb/bass.npz',files=np.array(c.file.tolist()),B=np.array([np.load(mp(f),mmap_mode='r')[:,:,:3].astype(np.float32).mean((1,2)) for f in c.file]))
    bz=np.load('emb/bass.npz'); bd=dict(zip(bz['files'],bz['B'])); KEEP=np.array([np.argsort(-bd[f])[:2] for f in c.file])
print(len(c),'clips',c.artist.nunique(),'artists',len(G),'genres',flush=True)
class Net(torch.nn.Module):
    def __init__(s):
        super().__init__(); s.enc=ClapAudioModelWithProjection.from_pretrained('models/clap_small').audio_model
        s.r=torch.nn.Sequential(torch.nn.Linear(R.shape[1],64),torch.nn.GELU()); s.head=torch.nn.Sequential(torch.nn.Dropout(.4),torch.nn.Linear(768+64,len(G)))
    def emb(s,x): return s.enc(input_features=x,is_longer=torch.zeros(len(x),1,dtype=torch.bool,device=x.device)).pooler_output
    def forward(s,x,r): return s.head(torch.cat([s.emb(x),s.r(r)],1))
pool=cf.ThreadPoolExecutor(6)
def batch(ix,train):
    X=np.stack(list(pool.map(lambda i:np.load(mp(c.file[i]),mmap_mode='r')[KEEP[i,np.random.randint(2)] if BASS else np.random.randint(3)] if train else np.load(mp(c.file[i])),ix))).astype(np.float32); return torch.from_numpy(X)
def spec(x):
    for i in range(len(x)):
        for _ in range(2):
            t=np.random.randint(0,120); a=np.random.randint(0,1001-t); x[i,:,a:a+t]=x[i].mean(); f=np.random.randint(0,9); b=np.random.randint(0,64-f); x[i,:,:,b:b+f]=x[i].mean()
    return x+torch.randn(len(x),1,1,1)*2   # level jitter, in dB
def fit(tr):
    torch.manual_seed(0); np.random.seed(0); net=Net().to(D); n=np.bincount(Y[tr],minlength=len(G)); w=torch.tensor((n.mean()/np.maximum(n,1))**.5,dtype=torch.float32,device=D)
    enc=list(net.enc.parameters()); hd=list(net.r.parameters())+list(net.head.parameters()); steps=E*(len(tr)//BS)
    opt=torch.optim.AdamW([{'params':enc,'lr':5e-5},{'params':hd,'lr':1e-3}],weight_decay=.05); sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda k:min(1,(k+1)/200)*.5*(1+math.cos(math.pi*min(1,k/steps))))
    ce=lambda o,t:torch.nn.functional.cross_entropy(o,t,weight=w,label_smoothing=.1); t0=time.time()
    for e in range(E):
        net.train(); net.enc.audio_encoder.batch_norm.eval(); p=np.random.permutation(tr); tot=0
        nxt=None
        for k in range(len(tr)//BS):
            i=p[k*BS:(k+1)*BS]; x=spec(batch(i,True)[:,None]).to(D); r=torch.from_numpy(R[i]).to(D); t=torch.from_numpy(Y[i]).to(D)
            lam=float(np.random.beta(.3,.3)); j=torch.randperm(len(i),device=D); o=net(lam*x+(1-lam)*x[j],lam*r+(1-lam)*r[j]); l=lam*ce(o,t)+(1-lam)*ce(o,t[j])
            opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step(); sch.step()
            if k%50==0: tot=float(l.detach())
        print(f'  epoch {e+1} loss {tot:.2f} {time.time()-t0:.0f}s',flush=True)
    return net.eval()
@torch.no_grad()
def pred(net,te):
    P=[]
    for k in range(0,len(te),24):
        i=te[k:k+24]; x=batch(i,False).reshape(-1,1,1001,64).to(D); r=torch.from_numpy(R[i]).to(D).repeat_interleave(3,0); P.append(net(x,r).softmax(1).reshape(len(i),3,-1).mean(1).cpu().numpy())
    return np.concatenate(P)
if ALL:
    net=fit(np.arange(len(c))); torch.save({'state':{k:v.half().cpu() if v.is_floating_point() else v.cpu() for k,v in net.state_dict().items()},'genres':[str(g) for g in G],'rhythm_mean':RM.tolist(),'rhythm_std':RS.tolist()},out); print('saved'); sys.exit()
P=np.zeros((len(c),len(G))); done=np.zeros(len(c),bool)
for n,(tr,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=1).split(Y,Y,c.artist)):
    if n>=NF: break
    net=fit(tr); P[te]=pred(net,te); done[te]=1; p=P[te].argmax(1); t3=(np.argsort(-P[te],1)[:,:3]==Y[te,None]).any(1)
    print(f'fold {n}: top1 {np.mean(p==Y[te]):.3f} balanced {bal(Y[te],p):.3f} top3 {t3.mean():.3f}',flush=True); np.savez(out,files=np.array(c.file[done].tolist()),P=P[done],G=G); del net; torch.mps.empty_cache()
