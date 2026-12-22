import argparse, json, math, time
from pathlib import Path
import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import resample_poly

parser = argparse.ArgumentParser()
parser.add_argument('--chunk', type=float, required=True)
args = parser.parse_args()
sr = 16000
chunk_samples = round(args.chunk * sr)
extras = list(range(1, 11))
assert chunk_samples % 320 == 0
assert all(round((10.0 - e) * sr) % 320 == 0 for e in extras)
options = ort.SessionOptions()
options.intra_op_num_threads = 4
model = ort.InferenceSession('modules/contentvec/contentvec-f.onnx', sess_options=options, providers=['CPUExecutionProvider'])
records = []
for path in sorted(Path('misc/context-study/long').glob('*.flac')):
    wav, wav_sr = sf.read(path, dtype='float32')
    wav = resample_poly(wav, sr, wav_sr).astype(np.float32)
    n_chunks = len(wav) // chunk_samples
    frame_count = chunk_samples // 320
    for chunk_index in range(round(11.0 / args.chunk), round(17.0 / args.chunk)):
        end = (chunk_index + 1) * chunk_samples
        results = {}
        for extra in extras:
            length = math.ceil((chunk_samples + round(min(args.chunk, 0.05) * sr) + int(0.012 * sr) + round(extra * sr)) / 160) * 160
            start = max(0, end-length)
            window = wav[start:end]
            if len(window) < length:
                window = np.pad(window, (length-len(window), 0))
            layer9, layer12 = model.run(['units9', 'unit12'], {'audio': window[None, :]})
            results[extra] = (layer9[0,-frame_count:,:],layer12[0,-frame_count:,:])
        for layer in (0, 1):
            ref = results[10.0][layer]
            for extra in extras[:-1]:
                x = results[extra][layer]
                distances = np.linalg.norm(x-ref, axis=1)
                records.append(dict(file=path.name, chunk_index=chunk_index, layer=[9,12][layer],
                    extra=extra, frame_l2=distances.tolist()))
    print(f'Completed {path.name}: selected 11–17 seconds', file=__import__('sys').stderr, flush=True)
print(json.dumps({'chunk_sec':args.chunk,'reference_extra':10.0,'records':records}))
