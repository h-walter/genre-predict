"""Cut each track on a rekordbox USB stick (or library) into 8-bar sections on rekordbox's beat grid; encode every section and blind windows (read-only).
usage: sections.py <stick root> out.npz  (ANLZ=<dir holding PIONEER/> when the analysis lives elsewhere, CACHE=<dir>)"""
import warnings; warnings.filterwarnings('ignore')
import sys,os,glob,subprocess,numpy as np,pandas as pd,torch,concurrent.futures as cf; sys.path.insert(0,'scripts')
import anlz; from rhythm import feat_audio; from transformers import ClapAudioModelWithProjection,ClapFeatureExtractor
ROOT=sys.argv[1]; W=480000
# MAP=<tsv of AnalysisDataPath, FolderPath>: rekordbox's local ANLZ files hold only a placeholder path
MAP={a[:-4]:p for a,p in (l.rstrip('\n').split('\t') for l in list(open(os.environ['MAP']))[1:])} if os.environ.get('MAP') else None; fe=ClapFeatureExtractor.from_pretrained('models/clap_small')
KINDS=['Intro','Up','Down','Chorus','Verse','Bridge','Outro']
def dec(f,r): return np.frombuffer(subprocess.run(['ffmpeg','-v','error','-nostdin','-threads','1','-i',f,'-vn','-ac','1','-ar',str(r),'-f','f32le','-'],capture_output=True).stdout,np.float32)
def bands(x):
    S=np.abs(np.fft.rfft(x))**2; fr=np.fft.rfftfreq(len(x),1/48000)
    return [10*np.log10(S[(fr>=a)&(fr<b)].sum()+1e-9) for a,b in((30,140),(140,2000),(2000,8000),(8000,16000))]
def one(stem):
    d=open(stem+'.DAT','rb').read(); f=MAP.get(stem[stem.index('/PIONEER/'):],'') if MAP is not None else ROOT+anlz.path(d)
    if not os.path.exists(stem+'.EXT') or not os.path.exists(f): return None
    bt=anlz.beats(d); ph=anlz.phrases(open(stem+'.EXT','rb').read()); a=dec(f,48000)
    if len(bt)<64 or ph is None or len(a)<3*W: return None
    mood,end,P=ph; t=np.array([x[1] for x in bt])/1000; down=[i for i,x in enumerate(bt) if x[0]==1]
    # 8-bar sections from the first downbeat; each is tagged with the phrase it starts in
    st=list(range(down[0],len(bt)-32,32)); lab=lambda b:([k for s,k in P if s<=b+1] or ['Intro'])[-1]
    cut=[]; feats=[]; kinds=[]
    for i in st:
        c=int((t[i]+t[i+32])/2*48000)-W//2
        if c<0 or c+W>len(a): continue
        cut.append(a[c:c+W]); x=a[int(t[i]*48000):int(t[i+32]*48000)]; feats.append(bands(x)+[10*np.log10((x**2).mean()+1e-9)]); kinds.append(KINDS.index(lab(i)) if lab(i) in KINDS else 4)
    # blind windows, as the current model predicts
    s=np.arange(0,len(a)-W+1,W//2); ba=np.array([(np.abs(np.fft.rfft(a[j:j+W]))[300:1400]**2).sum() for j in s])
    keep=np.sort(np.argsort(-ba)[:max(1,len(s)*2//3)]); keep=keep[np.linspace(0,len(keep)-1,min(12,len(keep))).astype(int)]
    r=np.convolve(ba,np.ones(5),'valid').argmax(); b=dec(f,22050)[int(s[r]/48000*22050):int((s[r]/48000+30)*22050)]
    # song layout: bpm, mood, share of beats in each phrase kind, phrase count/length, longest Down, intro bars, length
    ln=np.diff([s_ for s_,_ in P]+[end]); share=[ln[[k==K for _,k in P]].sum()/max(end,1) for K in KINDS]
    downs=[l for l,(_,k) in zip(ln,P) if k=='Down']
    lay=[60/np.median(np.diff(t)),mood,*share,len(P),np.mean(ln)/4,max(downs,default=0)/4,len(downs),ln[0]/4 if P[0][1]=='Intro' else 0,t[-1]/60]
    return f,fe(cut,sampling_rate=48000,return_tensors='pt').input_features,np.array(feats,np.float32),np.array(kinds),fe([a[s[k]:s[k]+W] for k in keep],sampling_rate=48000,return_tensors='pt').input_features,feat_audio(b),np.array(lay,np.float32)
if __name__=='__main__':
    ck=torch.load('models/ft_all.pt',weights_only=True); G=np.array(ck['genres']); RM,RS=np.array(ck['rhythm_mean'],np.float32),np.array(ck['rhythm_std'],np.float32)
    class Net(torch.nn.Module):
        def __init__(s): super().__init__(); s.enc=ClapAudioModelWithProjection.from_pretrained('models/clap_small').audio_model; s.r=torch.nn.Sequential(torch.nn.Linear(len(RM),64),torch.nn.GELU()); s.head=torch.nn.Sequential(torch.nn.Dropout(.4),torch.nn.Linear(832,len(G)))
        def emb(s,x): return s.enc(input_features=x,is_longer=torch.zeros(len(x),1,dtype=torch.bool,device=x.device)).pooler_output
    net=Net(); net.load_state_dict(ck['state']); net=net.float().eval().to('mps')
    def enc(x,r):
        E=[];O=[]
        for k in range(0,len(x),32):
            e=net.emb(x[k:k+32].to('mps')); E.append(e.cpu().numpy()); O.append(net.head(torch.cat([e,net.r(r.repeat(len(e),1))],1)).softmax(1).cpu().numpy())
        return np.concatenate(E),np.concatenate(O)
    stems=sorted(p[:-4] for p in glob.glob(os.environ.get('ANLZ',ROOT)+'/PIONEER/USBANLZ/*/*/ANLZ0000.DAT')); CD=os.environ.get('CACHE','emb/mine_sec'); os.makedirs(CD,exist_ok=True)
    cache=lambda st:CD+'/'+st.split('/')[-3]+'_'+st.split('/')[-2]+'.npz'; todo=[st for st in stems if not os.path.exists(cache(st))]
    # per-track cache, so an interrupted run resumes
    with cf.ThreadPoolExecutor(3) as ex, torch.no_grad():
        for n,(st,res) in enumerate(zip(todo,ex.map(one,todo))):
            if res is None: np.savez(cache(st),skip=1); continue
            f,x,sf,sk,bx,rr,lay=res; r=torch.from_numpy((rr-RM)/RS).to('mps')[None]; se,sp=enc(x,r); be,bp=enc(bx,r)
            np.savez(cache(st),path=f,SE=se,SP=sp,SF=sf,SK=sk,BE=be.mean(0),BP=bp.mean(0),R=rr,LAY=lay)
            if n%25==0: print(n,len(todo),flush=True)
    out={k:[] for k in 'files SE SP SF SK ST BE BP R LAY'.split()}
    for st in stems:
        z=np.load(cache(st))
        if 'skip' in z: continue
        out['files'].append(str(z['path'])); out['ST'].append(len(z['SE']))
        for k in 'SE SP SF SK BE BP R LAY'.split(): out[k].append(z[k])
    cat=lambda k:np.concatenate(out[k]); stk=lambda k:np.stack(out[k])
    np.savez(sys.argv[2],files=np.array(out['files']),G=G,KINDS=np.array(KINDS),SE=cat('SE'),SP=cat('SP'),SF=cat('SF'),SK=cat('SK'),ST=np.array(out['ST']),
             BE=stk('BE'),BP=stk('BP'),R=stk('R'),LAY=stk('LAY')); print('DONE',len(out['files']),'tracks',sum(out['ST']),'sections')
