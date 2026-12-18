"""Tempo-strength features per clip: onset autocorrelation at 60-200 BPM for low/mid/high bands, plus level statistics. Plain FFT maths, easy to port."""
import sys,os,subprocess,numpy as np,concurrent.futures as cf
SR=22050; H=256; N=1024; BPM=np.arange(60,201,4)
win=np.hanning(N); fr=np.fft.rfftfreq(N,1/SR); bands=[(30,150),(150,2000),(2000,10000)]; B=[(fr>=a)&(fr<b) for a,b in bands]
def feat_audio(a):
    a=a[:len(a)//H*H]; i=np.arange(0,len(a)-N,H)[:,None]+np.arange(N); S=np.abs(np.fft.rfft(a[i]*win,axis=1)); out=[]
    L=np.log1p(S*50); P=np.array([(S[:,b]**2).sum(1) for b in B])
    for m in B:
        o=np.maximum(np.diff(L[:,m],axis=0),0).sum(1); o=o-np.convolve(o,np.ones(86)/86,'same'); n=len(o)
        ac=np.fft.irfft(np.abs(np.fft.rfft(o,2*n))**2)[:n]; ac/=ac[0]+1e-9
        # mean over 1,2,4 beats, so a tempo has to hold up over a bar
        lag=60/BPM*SR/H; out.append(np.mean([[ac[int(l*k*(1-2/b)):int(np.ceil(l*k*(1+2/b)))+1].max() for l,b in zip(lag,BPM)] for k in(1,2,4)],0))
    e=np.log10(P.mean(1)+1e-9); tot=(S**2).sum(1)
    extra=np.r_[e-e.mean(),e.mean(),[np.log10(p+1e-9).std() for p in P],np.log10(tot+1e-9).std(),np.mean((S*fr).sum(1)/(S.sum(1)+1e-9))/5000]
    return np.r_[np.concatenate(out),extra].astype(np.float32)
def one(f):
    a=np.frombuffer(subprocess.run(['ffmpeg','-v','error','-nostdin','-threads','1','-i',f,'-ac','1','-ar',str(SR),'-f','f32le','-'],capture_output=True).stdout,np.float32)
    return f,(feat_audio(a) if len(a)>SR*8 else None)
if __name__=='__main__':
    t=np.arange(SR*20)/SR; click=np.zeros(len(t),np.float32)
    for k in range(int(20*174/60)): s=int(k*60/174*SR); click[s:s+2000]+=np.sin(2*np.pi*60*t[:2000])*np.exp(-t[:2000]*40)
    assert abs(BPM[feat_audio(click)[:36].argmax()]-174)<=4 or abs(BPM[feat_audio(click)[:36].argmax()]-87)<=3
    print('click peak',BPM[feat_audio(click)[:36].argmax()])
    files=[l.rstrip('\n') for l in open(sys.argv[1])]; o=sys.argv[2]; F=[];X=[]
    if os.path.exists(o): z=np.load(o); F=list(z['files']); X=list(z['X'])
    s=set(F)
    with cf.ProcessPoolExecutor(6) as ex:
        for f,x in ex.map(one,[f for f in files if f not in s],chunksize=16):
            if x is not None: F.append(f); X.append(x)
    np.savez(o,files=np.array(F),X=np.array(X)); print('DONE',len(F))
