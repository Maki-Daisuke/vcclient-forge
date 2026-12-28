import numpy as np, onnxruntime as ort, soundfile as sf
from scipy.signal import resample_poly

opt=ort.SessionOptions(); opt.intra_op_num_threads=4
model=ort.InferenceSession('modules/fcpe/fcpe.onnx',sess_options=opt,providers=['CPUExecutionProvider'])
for filename in ['jvs001.wav','jvs002.wav','jvs003.wav']:
    x,sr=sf.read('misc/context-study/audio/'+filename,dtype='float32')
    wav=resample_poly(x,16000,sr).astype(np.float32)[:6*16000]
    results={}
    for frames in [0,1,2,4,8,16,32]:
        y=np.pad(wav,(frames*160,0))
        f0=model.run(['f0_hz'],{'audio':y[None,:,None]})[0][0,:,0][-50:]
        results[frames]=f0
    a=results[0]
    print(filename)
    for k in results:
        b=results[k]
        mask=(a>0)&(b>0)
        diff=np.abs(1200*np.log2(b[mask]/a[mask]))
        print(k,'frames', 'avg_cents',round(float(diff.mean()),4) if diff.size else None,'voicing_mismatches',int(((a>0)!=(b>0)).sum()),'both',int(mask.sum()))
