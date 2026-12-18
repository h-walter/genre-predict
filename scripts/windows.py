"""Every 10 s window (5 s hop) of full-length test clips: CLAP embedding plus loudness/bass per half second. -> gs/windows.npz"""
import sys,subprocess,csv,numpy as np,torch
from transformers import ClapAudioModelWithProjection,ClapFeatureExtractor
fe=ClapFeatureExtractor.from_pretrained('models/clap_small'); m=ClapAudioModelWithProjection.from_pretrained('models/clap_small').eval().to('mps'); W=480000;H=240000
X=[];T=[];I=[];BA=[];RM=[];F=[]
rows=list(csv.DictReader(open(sys.argv[1])))
for n,r in enumerate(rows):
    a=np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',r['file'],'-ac','1','-ar','48000','-f','f32le','-'],capture_output=True).stdout,np.float32)
    if len(a)<60*48000: continue
    s=np.arange(0,len(a)-W+1,H); x=fe([a[i:i+W] for i in s],sampling_rate=48000,return_tensors='pt').input_features.to('mps')
    with torch.no_grad(): e=m(input_features=x,is_longer=torch.zeros(len(x),1,dtype=torch.bool,device='mps')).audio_embeds.float().cpu().numpy()
    k=len(a)//24000; b=a[:k*24000].reshape(k,24000); S=np.abs(np.fft.rfft(b,axis=1))**2   # 2 Hz bins, half-second blocks
    X.append(e);T.append(s/48000);I+= [len(F)]*len(s); BA.append(np.pad(10*np.log10(S[:,15:70].sum(1)+1e-3),(0,400-k),constant_values=np.nan)); RM.append(np.pad(10*np.log10(S.sum(1)+1e-3),(0,400-k),constant_values=np.nan)); F.append(r['file'])
    if n%200==0: print(n,flush=True)
np.savez('gs/windows.npz',X=np.concatenate(X),t=np.concatenate(T),i=np.array(I),bass=np.array(BA),rms=np.array(RM),files=np.array(F)); print('DONE',len(F))
