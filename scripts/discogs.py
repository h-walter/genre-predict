"""Discogs-EffNet (Essentia, CC BY-NC-SA: personal tests only) on whole tracks: mean embedding [1280] and mean style scores [400].
usage: discogs.py tracks.csv out.npz   (models in ext/discogs/, see essentia.upf.edu/models)"""
import sys,os,numpy as np,pandas as pd
from essentia.standard import MonoLoader,TensorflowPredictEffnetDiscogs,TensorflowPredict2D
D='ext/discogs/'; emb=TensorflowPredictEffnetDiscogs(graphFilename=D+'discogs-effnet-bs64-1.pb',output='PartitionedCall:1')
head=TensorflowPredict2D(graphFilename=D+'genre_discogs400-discogs-effnet-1.pb',input='serving_default_model_Placeholder',output='PartitionedCall:0')
fs=pd.read_csv(sys.argv[1]).file.tolist(); E=[];P=[]
for n,f in enumerate(fs):
    e=emb(MonoLoader(filename=f,sampleRate=16000,resampleQuality=4)()); E.append(e.mean(0)); P.append(head(e).mean(0))
    if n%25==0: print(n,len(fs),flush=True)
np.savez(sys.argv[2],files=np.array(fs),E=np.stack(E),P=np.stack(P)); print('DONE',len(fs))
