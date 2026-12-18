import numpy as np,onnxruntime as ort,os,time
from onnxruntime.quantization import quantize_dynamic,QuantType
quantize_dynamic('models/genre.onnx','models/genre_int8.onnx',weight_type=QuantType.QInt8,op_types_to_quantize=['MatMul','Gemm'],per_channel=True)
z=np.load('gs/mels.npz'); k=np.random.default_rng(0).choice(len(z['i']),400,replace=False); M=z['M'][k].astype(np.float32)[:,None]; R=z['R'][z['i'][k]].astype(np.float32); o={}
for f in('genre','genre_int8'):
    s=ort.InferenceSession(f'models/{f}.onnx',providers=['CPUExecutionProvider']); t=time.time(); o[f]=np.concatenate([s.run(None,{'mel':M[i:i+1],'rhythm':R[i:i+1]})[0] for i in range(400)]); print(f,round(os.path.getsize(f'models/{f}.onnx')/1e6),'MB',round((time.time()-t)/400*1000),'ms')
a,b=o.values(); print('same top subgenre',np.mean(a.argmax(1)==b.argmax(1)),'mean abs diff',np.abs(a-b).mean())
