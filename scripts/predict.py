"""Predict genre for audio files (read-only). usage: predict.py list.txt out.csv"""
import warnings; warnings.filterwarnings('ignore')
import sys,os,subprocess,numpy as np,pandas as pd,torch,joblib,concurrent.futures as cf; sys.path.insert(0,'scripts'); from tree import *; from rhythm import feat_audio
from transformers import ClapAudioModelWithProjection,ClapFeatureExtractor
W=480000; fe=ClapFeatureExtractor.from_pretrained('models/clap_small')
def dec(f,r): return np.frombuffer(subprocess.run(['ffmpeg','-v','error','-nostdin','-threads','1','-i',f,'-vn','-ac','1','-ar',str(r),'-f','f32le','-'],capture_output=True).stdout,np.float32)
def prep(f):
    a=dec(f,48000)
    if len(a)<3*W: return f,None,None
    s=np.arange(0,len(a)-W+1,W//2); ba=np.array([(np.abs(np.fft.rfft(a[i:i+W]))[300:1400]**2).sum() for i in s])
    keep=np.sort(np.argsort(-ba)[:max(1,len(s)*2//3)]); keep=keep[np.linspace(0,len(keep)-1,min(12,len(keep))).astype(int)]
    r=np.convolve(ba,np.ones(5),'valid').argmax(); t0=s[r]/48000; b=dec(f,22050)[int(t0*22050):int((t0+30)*22050)]
    return f,fe([a[s[k]:s[k]+W] for k in keep],sampling_rate=48000,return_tensors='pt').input_features,feat_audio(b)
if __name__=='__main__':
    ck=torch.load('models/ft_all.pt',weights_only=True); G=np.array(ck['genres']); h=joblib.load('models/head.joblib'); RM,RS=np.array(ck['rhythm_mean'],np.float32),np.array(ck['rhythm_std'],np.float32)
    base=ClapAudioModelWithProjection.from_pretrained('models/clap_small').eval().to('mps')
    class Net(torch.nn.Module):
        def __init__(s): super().__init__(); s.enc=ClapAudioModelWithProjection.from_pretrained('models/clap_small').audio_model; s.r=torch.nn.Sequential(torch.nn.Linear(len(RM),64),torch.nn.GELU()); s.head=torch.nn.Sequential(torch.nn.Dropout(.4),torch.nn.Linear(832,len(G)))
        def forward(s,x,r): return s.head(torch.cat([s.enc(input_features=x,is_longer=torch.zeros(len(x),1,dtype=torch.bool,device=x.device)).pooler_output,s.r(r)],1))
    net=Net(); net.load_state_dict(ck['state']); net=net.float().eval().to('mps'); out=[]
    with cf.ThreadPoolExecutor(6) as ex, torch.no_grad():
        for f,x,r in ex.map(prep,[l.rstrip('\n') for l in open(sys.argv[1])]):
            if x is None: continue
            x=x.to('mps'); pf=net(x,torch.from_numpy((r-RM)/RS).to('mps').repeat(len(x),1)).softmax(1).mean(0).cpu().numpy()
            e=base(input_features=x,is_longer=torch.zeros(len(x),1,dtype=torch.bool,device='mps')).audio_embeds.float().mean(0).cpu().numpy(); ph=h.predict_proba(np.r_[e,r][None])[0]
            p=(pf+ph)/2; Q,B=roll(p[None],G); o=np.argsort(-Q[0])[:3]; sub=[g for g in G if PARENT[g]==B[o[0]]]; ps=np.array([p[list(G).index(g)] for g in sub]); k=ps.argmax()
            out.append([f,B[o[0]],round(float(Q[0][o[0]]),3),sub[k],round(float(ps[k]/ps.sum()),3),B[o[1]],B[o[2]]])
    pd.DataFrame(out,columns='file broad conf sub sub_share second third'.split()).to_csv(sys.argv[2],index=False); print('DONE',len(out))
