"""CLAP (laion/clap-htsat-unfused; larger_clap_music ships with unset batch-norm stats and is unusable) audio embeddings: three 10 s windows per clip -> emb/<model>.npz (files, X[n,3,d]). Resumable."""
import sys,os,subprocess,numpy as np,torch,concurrent.futures as cf
from transformers import ClapAudioModelWithProjection,ClapFeatureExtractor
src,out=sys.argv[1],sys.argv[2]
files=[l.rstrip('\n') for l in open(src)]
os.makedirs('emb',exist_ok=True)
old=np.load(out,allow_pickle=False) if os.path.exists(out) else None
F=list(old['files']) if old else []; X=[old['X']] if old else []
seen=set(F); files=[f for f in files if f not in seen]; print(len(seen),'cached',len(files),'to do',flush=True)
fe=ClapFeatureExtractor.from_pretrained('models/clap_small'); m=ClapAudioModelWithProjection.from_pretrained('models/clap_small').eval().to('mps')
W=480000
def load(f):
    p=subprocess.run(['ffmpeg','-v','error','-nostdin','-i',f,'-ac','1','-ar','48000','-f','f32le','-'],capture_output=True)
    a=np.frombuffer(p.stdout,np.float32)
    if len(a)<W: return f,None
    s=np.linspace(0,len(a)-W,3).astype(int)
    return f,fe([a[i:i+W] for i in s],sampling_rate=48000,return_tensors='pt').input_features
def save(): np.savez(out,files=np.array(F),X=np.concatenate(X))
with cf.ThreadPoolExecutor(10) as ex, torch.no_grad():
    for i in range(0,len(files),16):
        r=[(f,x) for f,x in ex.map(load,files[i:i+16]) if x is not None]
        if not r: continue
        x=torch.cat([x for _,x in r]).to('mps'); e=m(input_features=x,is_longer=torch.zeros(len(x),1,dtype=torch.bool,device='mps')).audio_embeds
        X.append(e.float().cpu().numpy().reshape(len(r),3,-1)); F+=[f for f,_ in r]
        if i%1600==0: print(i,flush=True); save()
save(); print('DONE',len(F))
