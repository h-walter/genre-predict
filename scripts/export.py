"""Export the fine-tuned model to ONNX (mel windows + rhythm -> 30 subgenre probabilities) and check it matches PyTorch."""
import warnings; warnings.filterwarnings('ignore')
import os,time,json,numpy as np,torch,onnxruntime as ort
from transformers import ClapAudioModelWithProjection
ck=torch.load('models/ft_all.pt',weights_only=True); n=len(ck['rhythm_mean']); g=len(ck['genres'])
class Net(torch.nn.Module):
    def __init__(s): super().__init__(); s.enc=ClapAudioModelWithProjection.from_pretrained('models/clap_small',attn_implementation='eager').audio_model; s.r=torch.nn.Sequential(torch.nn.Linear(n,64),torch.nn.GELU()); s.head=torch.nn.Sequential(torch.nn.Dropout(.4),torch.nn.Linear(832,g)); s.register_buffer('m',torch.tensor(ck['rhythm_mean']).float()); s.register_buffer('s',torch.tensor(ck['rhythm_std']).float())
    def forward(s,mel,rhythm): return s.head(torch.cat([s.enc(input_features=mel,is_longer=torch.zeros(1,1,dtype=torch.bool)).pooler_output,s.r((rhythm-s.m)/s.s)],1)).softmax(1)
net=Net(); net.load_state_dict(ck['state'],strict=False); net=net.float().eval()
z=np.load('gs/mels.npz'); k=np.random.default_rng(0).choice(len(z['i']),60,replace=False); M=z['M'][k].astype(np.float32)[:,None]; R=z['R'][z['i'][k]].astype(np.float32)
torch.onnx.export(net,(torch.from_numpy(M[:1]),torch.from_numpy(R[:1])),'models/genre.onnx',input_names=['mel','rhythm'],output_names=['probs'],opset_version=17,dynamo=False)
import onnx; from onnxconverter_common import float16
onnx.save(float16.convert_float_to_float16(onnx.load('models/genre.onnx'),keep_io_types=True),'models/genre_fp16.onnx')
json.dump({'genres':ck['genres']},open('models/genre.json','w'))
with torch.no_grad(): a=np.concatenate([net(torch.from_numpy(M[i:i+1]),torch.from_numpy(R[i:i+1])).numpy() for i in range(60)])
for f in('genre.onnx','genre_fp16.onnx'):
    try:
        s=ort.InferenceSession('models/'+f,providers=['CPUExecutionProvider']); t=time.time(); b=np.concatenate([s.run(None,{'mel':M[i:i+1],'rhythm':R[i:i+1]})[0] for i in range(60)]); print(f,f'{os.path.getsize("models/"+f)/1e6:.0f} MB, {(time.time()-t)/60*1000:.0f} ms per window on CPU, max difference {np.abs(a-b).max():.4f}, same top answer {np.mean(a.argmax(1)==b.argmax(1)):.0%}')
    except Exception as e: print(f,'FAILED',str(e)[:300])
