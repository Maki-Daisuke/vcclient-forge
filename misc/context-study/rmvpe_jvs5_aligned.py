import argparse, json, math, sys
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
extras = list(range(1, 6))
assert chunk_samples % 160 == 0
options = ort.SessionOptions()
options.intra_op_num_threads = 4
model = ort.InferenceSession('modules/rmvpe/rmvpe_20231006.onnx', sess_options=options, providers=['CPUExecutionProvider'])
records = []
for path in sorted(Path('misc/context-study/audio').glob('*.wav')):
    wav, wav_sr = sf.read(path, dtype='float32')
    wav = resample_poly(wav, sr, wav_sr).astype(np.float32)
    frame_count = chunk_samples // 160
    for chunk_index in range(round(7.0 / args.chunk)):
        end = (chunk_index + 1) * chunk_samples
        results = {}
        for extra in extras:
            nominal = chunk_samples + int(min(args.chunk, 0.05) * sr) + int(0.012 * sr) + extra * sr
            blocks = max(1, round((nominal / 160 + 1) / 32))
            length = 160 * (32 * blocks - 1)
            window = wav[max(0, end-length):end]
            if len(window) < length:
                window = np.pad(window, (length-len(window), 0) )
            assert len(window) == length
            pitch = model.run(['pitchf'], {'waveform': window[None, :], 'threshold': np.array([0.3], dtype=np.float32)})[0][0]
            results[extra] = pitch[-frame_count:]
        ref = results[5]
        for extra in extras[:-1]:
            candidate = results[extra]
            assert len(candidate) == len(ref) == frame_count
            both = (ref > 0) & (candidate > 0)
            errors = np.abs(1200 * np.log2(candidate[both] / ref[both]))
            records.append(dict(file=path.name, chunk_index=chunk_index, extra=extra,
                total=frame_count, reference_voiced=int((ref > 0).sum()),
                candidate_voiced=int((candidate > 0).sum()),
                voicing_mismatch=int(((candidate > 0) != (ref > 0)).sum()),
                cents_errors=errors.tolist()))
    print(f'Completed {path.name}', file=sys.stderr, flush=True)
print(json.dumps({'chunk_sec':args.chunk,'reference_extra':5.0,'alignment':'nearest 160*(32*n-1) samples, input length','records':records}))
