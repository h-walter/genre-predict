"""mir-aidj/EDM-subgenre-classifier (MIT; 30 Beatport subgenres) on a 2-minute stretch from 30 % into each track,
prepared as in its feature_extraction.py except the mel is log-scaled and the whole tempogram used:
its prediction script feeds raw power mels and scores 9 % on Beatport clips; log mels score 45 % (training mels were made by code not in the repo). Saves mean penultimate features [512] and mean scores [30].
usage: edm.py tracks.csv out.npz   (repo cloned at ext/edm)"""
import sys,os,warnings,numpy as np,pandas as pd,torch,librosa; warnings.filterwarnings('ignore')
sys.path.insert(0,'ext/edm'); import model as M,modules,__main__
__main__.Joint_ShortChunkCNN_Res=M.Joint_ShortChunkCNN_Res
nn=torch.nn; import pickle,types,collections,torch._utils as U
# The legacy file format can't use weights_only; this unpickler refuses every class but the ones the file was checked to use.
OK={('__main__','Joint_ShortChunkCNN_Res'):M.Joint_ShortChunkCNN_Res,('modules','Res_2d'):modules.Res_2d,('collections','OrderedDict'):collections.OrderedDict,
    ('torch','FloatStorage'):torch.FloatStorage,('torch','LongStorage'):torch.LongStorage,('torch','device'):torch.device,('torch._utils','_rebuild_parameter'):U._rebuild_parameter,
    ('torch._utils','_rebuild_tensor_v2'):U._rebuild_tensor_v2,**{(c.__module__,c.__name__):c for c in(nn.ReLU,nn.BatchNorm1d,nn.BatchNorm2d,nn.Conv1d,nn.Conv2d,nn.Dropout,nn.Linear,nn.AvgPool1d,nn.MaxPool1d,nn.GRU,nn.parallel.DataParallel)}}
class Stub:   # the saved model carries an unused GRU whose old state current torch can't restore
    def __setstate__(s,d): s.__dict__.update(d)
OK[('torch.nn.modules.rnn','GRU')]=Stub
class Only(pickle.Unpickler):
    def find_class(s,m,n):
        if (m,n) not in OK: raise pickle.UnpicklingError(f'refused {m}.{n}')
        return OK[m,n]
net=torch.load('ext/edm/model_pkl/joint-model-all-2500.pkl',weights_only=False,map_location='cpu',pickle_module=types.SimpleNamespace(Unpickler=Only,load=pickle.load,__name__='pickle'))
old=getattr(net,'module',net); sd={}
def walk(m,p=''):
    for k,v in {**m.__dict__.get('_parameters',{}),**m.__dict__.get('_buffers',{})}.items():
        if v is not None: sd[p+k]=v.data if hasattr(v,'data') else v
    for k,c in m.__dict__.get('_modules',{}).items(): walk(c,p+k+'.')
walk(old); net=getattr(M,os.environ.get("EDM_CLASS","Joint_ShortChunkCNN_Res"))(); r=net.load_state_dict(sd,strict=False); assert not r.missing_keys,r.missing_keys; print('unused weights:',r.unexpected_keys); net=net.eval()
feat=[]; net.dense1.register_forward_hook(lambda m,i,o:feat.append(o.detach()))
z=lambda t:(t-t.mean())/t.std()
def prep(f):
    d=librosa.get_duration(path=f); y,_=librosa.load(f,sr=22050,offset=max(0,d*.3 if d>200 else 0),duration=120)
    S=librosa.feature.melspectrogram(y=y,sr=22050); o=librosa.onset.onset_strength(y=y,sr=22050,hop_length=512)
    a=librosa.feature.tempogram(onset_envelope=o,sr=22050,hop_length=512); fo=librosa.feature.fourier_tempogram(onset_envelope=o,sr=22050,hop_length=512)
    a=z(a.astype(np.float32)); fo=z(np.real(fo).astype(np.float32)); S=z(librosa.power_to_db(S).astype(np.float32)[:,:5168]); k=min(a.shape[1]//50,S.shape[1]//200)
    return [torch.from_numpy(np.stack([x[:,c*w:(c+1)*w] for c in range(k)])) for x,w in((a,50),(fo,50),(S,200))]
fs=pd.read_csv(sys.argv[1]).file.tolist(); E=[];P=[]
with torch.no_grad():
    for n,f in enumerate(fs):
        a,fo,S=prep(f); feat.clear(); p=net(a.view(-1,384,50),fo.view(-1,193,50),S.view(-1,1,128,200))
        P.append(p.mean(0).numpy()); E.append(feat[0].mean(0).numpy())
        if n%25==0: print(n,len(fs),flush=True)
np.savez(sys.argv[2],files=np.array(fs),E=np.stack(E),P=np.stack(P),G=pd.read_csv('ext/edm/genre_list.csv')['0'].values); print('DONE',len(fs))
