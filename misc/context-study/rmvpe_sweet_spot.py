"""Compare RMVPE output with aligned inputs nearest nominal Extra 1.0-2.0 s."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import resample_poly

parser = argparse.ArgumentParser()
parser.add_argument("--chunk", type=float, required=True)
args = parser.parse_args()
sr = 16000
chunk_samples = round(args.chunk * sr)
assert chunk_samples % 160 == 0
base = chunk_samples + int(min(args.chunk, 0.05) * sr) + int(0.012 * sr)
nominals = [round(n / 10, 1) for n in range(10, 21)] + [5.0]

def length_for_extra(extra):
    nominal_samples = base + round(extra * sr)
    blocks = max(1, round((nominal_samples / 160 + 1) / 32))
    return 160 * (32 * blocks - 1)

mapping = {str(e): length_for_extra(e) for e in nominals}
lengths = sorted(set(mapping.values()))
reference_length = mapping["5.0"]
opts = ort.SessionOptions()
opts.intra_op_num_threads = 4
model = ort.InferenceSession("modules/rmvpe/rmvpe_20231006.onnx", sess_options=opts, providers=["CPUExecutionProvider"])
records = []
for path in sorted(Path("misc/context-study/audio").glob("*.wav")):
    wav, source_rate = sf.read(path, dtype="float32")
    wav = resample_poly(wav, sr, source_rate).astype(np.float32)
    for chunk_index in range(round(7 / args.chunk)):
        end = (chunk_index + 1) * chunk_samples
        count = chunk_samples // 160
        outputs = {}
        for length in lengths:
            window = wav[max(0, end - length):end]
            if len(window) < length:
                window = np.pad(window, (length - len(window), 0))
            pitch = model.run(["pitchf"], {"waveform": window[None, :], "threshold": np.array([0.3], dtype=np.float32)})[0][0]
            outputs[length] = pitch[-count:]
        reference = outputs[reference_length]
        for length in lengths:
            if length == reference_length:
                continue
            pitch = outputs[length]
            both = (reference > 0) & (pitch > 0)
            errors = np.abs(1200 * np.log2(pitch[both] / reference[both]))
            records.append({"file": path.name, "chunk_index": chunk_index, "input_samples": length,
                            "effective_extra_samples": length-base, "total": count,
                            "voicing_mismatch": int(((pitch > 0) != (reference > 0)).sum()),
                            "cents_errors": errors.tolist()})
    print(f"Completed {path.name}", file=sys.stderr, flush=True)
print(json.dumps({"chunk_sec": args.chunk, "base_samples": base,
                  "nominal_to_samples": mapping, "reference_samples": reference_length, "records": records}))
