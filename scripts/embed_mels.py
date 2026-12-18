"""Frozen CLAP embeddings from cached mels (fast path of embed.py)."""
import sys,os,numpy as np,torch
from transformers import ClapAudioModelWithProjection
m=ClapAudioModelWithProjection.from_pretrained('models/clap_small').eval().to('mps'); F=[l.rstrip('\n') for l in open(sys.argv[1])]; F=[f for f in F if os.path.exists('mels/'+os.path.basename(f)[:-5]+'.npy')]; X=[]
with torch.no_grad():
    for k in range(0,len(F),24):
        x=torch.from_numpy(np.stack([np.load('mels/'+os.path.basename(f)[:-5]+'.npy') for f in F[k:k+24]]).astype(np.float32)).reshape(-1,1,1001,64).to('mps')
        X.append(m(input_features=x,is_longer=torch.zeros(len(x),1,dtype=torch.bool,device='mps')).audio_embeds.float().cpu().numpy().reshape(-1,3,512))
np.savez(sys.argv[2],files=np.array(F),X=np.concatenate(X)); print('DONE',len(F))
