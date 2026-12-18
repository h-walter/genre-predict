"""Cache CLAP log-mels: mels/<clip>.npy, float16 [3,1001,64] (three 10 s windows). Resumable."""
import sys,os,subprocess,numpy as np,concurrent.futures as cf
W=480000
def one(f):
    from transformers import ClapFeatureExtractor
    global FE
    if 'FE' not in globals(): FE=ClapFeatureExtractor.from_pretrained('models/clap_small')
    o='mels/'+os.path.basename(f)[:-5]+'.npy'
    if os.path.exists(o): return 1
    a=np.frombuffer(subprocess.run(['ffmpeg','-v','error','-nostdin','-threads','1','-i',f,'-ac','1','-ar','48000','-f','f32le','-'],capture_output=True).stdout,np.float32)
    if len(a)<W: return 0
    x=FE([a[i:i+W] for i in np.linspace(0,len(a)-W,3).astype(int)],sampling_rate=48000,return_tensors='np')['input_features'][:,0]
    np.save(o+'.tmp.npy',x.astype(np.float16)); os.rename(o+'.tmp.npy',o); return 1
if __name__=='__main__':
    os.makedirs('mels',exist_ok=True); fs=[l.rstrip('\n') for l in open(sys.argv[1])]
    with cf.ProcessPoolExecutor(8) as ex: print('DONE',sum(ex.map(one,fs,chunksize=16)),len(fs))
