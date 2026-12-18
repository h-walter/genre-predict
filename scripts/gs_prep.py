"""Beatport test tracks: mels of 10 s windows (bass-poor third dropped) and rhythm on the loudest 30 s."""
import sys,os,subprocess,csv,numpy as np,concurrent.futures as cf
sys.path.insert(0,'scripts'); from rhythm import feat_audio
W=480000
def one(f):
    from transformers import ClapFeatureExtractor
    global FE
    if 'FE' not in globals(): FE=ClapFeatureExtractor.from_pretrained('models/clap_small')
    a=np.frombuffer(subprocess.run(['ffmpeg','-v','error','-threads','1','-i',f,'-ac','1','-ar','48000','-f','f32le','-'],capture_output=True).stdout,np.float32)
    if len(a)<3*W: return f,None,None
    s=np.arange(0,len(a)-W+1,W//2); ba=np.array([(np.abs(np.fft.rfft(a[i:i+W]))[300:1400]**2).sum() for i in s])  # 30-140 Hz
    keep=np.sort(np.argsort(-ba)[:max(1,len(s)*2//3)])[::2]
    x=FE([a[s[k]:s[k]+W] for k in keep],sampling_rate=48000,return_tensors='np')['input_features'][:,0].astype(np.float16)
    r=np.convolve(ba,np.ones(5),'valid').argmax() if len(ba)>=5 else 0; seg=a[s[r]:s[r]+3*W]
    b=np.frombuffer(subprocess.run(['ffmpeg','-v','error','-f','f32le','-ar','48000','-ac','1','-i','pipe:0','-ar','22050','-f','f32le','-'],input=seg.tobytes(),capture_output=True).stdout,np.float32)
    return f,x,feat_audio(b)
if __name__=='__main__':
    fs=[r['file'] for r in csv.DictReader(open('gs/clips.csv'))]; F=[];M=[];R=[];I=[]
    with cf.ProcessPoolExecutor(8) as ex:
        for f,x,r in ex.map(one,fs,chunksize=8):
            if x is not None: I+=[len(F)]*len(x); F.append(f); M.append(x); R.append(r)
    np.savez('gs/mels.npz',files=np.array(F),M=np.concatenate(M),i=np.array(I),R=np.array(R)); print('DONE',len(F),len(I))
