"""Compare FAISS search latency and CPU time at Forge's streaming batch sizes."""

import argparse
import json
import os
import time
from pathlib import Path

import faiss
import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import resample_poly

root = Path(__file__).resolve().parents[2]
study = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--paced-only", action="store_true", help="Space searches by the chunk duration."
)
parser.add_argument("--chunk-ms", nargs="+", type=int, choices=(100, 300, 500))
parser.add_argument("--threads", nargs="+", type=int)
parser.add_argument("--repetitions", type=int)
parser.add_argument("--dimensions", type=int, choices=(256, 768))
parser.add_argument("--output", type=Path)
args = parser.parse_args()
options = ort.SessionOptions()
options.intra_op_num_threads = 4
session = ort.InferenceSession(
    str(root / "modules/contentvec/contentvec-f.onnx"),
    options,
    providers=["CPUExecutionProvider"],
)
clip, rate = sf.read(study / "audio/jvs001.wav", dtype="float32")
audio = resample_poly(clip, 16000, rate)[None, :]
units9, unit12 = session.run(["units9", "unit12"], {"audio": audio})
queries = {256: units9[0], 768: unit12[0]}
del session

max_threads = faiss.omp_get_max_threads()
default_threads = [max_threads, 4, 1] if args.paced_only else [max_threads, 8, 4, 2, 1]
thread_counts = list(
    dict.fromkeys(
        args.threads or [count for count in default_threads if count <= max_threads]
    )
)
if any(count <= 0 or count > max_threads for count in thread_counts):
    parser.error(f"thread counts must be between 1 and {max_threads}")
if args.repetitions is not None and args.repetitions < 1:
    parser.error("--repetitions must be positive")
chunk_sizes = args.chunk_ms or ([100] if args.paced_only else [100, 300, 500])
rows = []
for path in sorted((root / "model_dir").glob("*/*.index")):
    with path.open("rb") as file:
        reader = faiss.PyCallbackIOReader(file.read)
        index = faiss.read_index(faiss.BufferedIOReader(reader))
    if args.dimensions is not None and index.d != args.dimensions:
        continue
    ivf = faiss.extract_index_ivf(index)
    print(
        f"{path.name}: {index.ntotal} vectors, {index.d} dimensions, {ivf.nprobe=}",
        flush=True,
    )
    for chunk_ms in chunk_sizes:
        frames = chunk_ms // 20
        features = queries[index.d]
        batches = [
            np.ascontiguousarray(features[start : start + frames])
            for start in range(0, len(features) - frames + 1, frames)
        ]
        expected = [index.search(batch, 1)[1] for batch in batches]
        for threads in thread_counts:
            faiss.omp_set_num_threads(threads)
            for batch, ids in zip(batches, expected):
                np.testing.assert_array_equal(index.search(batch, 1)[1], ids)
            paced = args.paced_only
            repetitions = args.repetitions or (32 if paced else 150)
            period = chunk_ms / 1000
            if paced:
                time.sleep(0.4)
            times_ms = []
            start = time.perf_counter()
            cpu_start = time.process_time()
            for repetition in range(repetitions):
                batch = batches[repetition % len(batches)]
                search_start = time.perf_counter_ns()
                index.search(batch, 1)
                times_ms.append((time.perf_counter_ns() - search_start) / 1e6)
                if paced:
                    time.sleep(
                        max(0, start + (repetition + 1) * period - time.perf_counter())
                    )
            cpu_seconds = time.process_time() - cpu_start
            elapsed = time.perf_counter() - start
            row = {
                "index": path.name,
                "dimensions": index.d,
                "index_vectors": index.ntotal,
                "nprobe": ivf.nprobe,
                "repetitions": repetitions,
                "chunk_ms": chunk_ms,
                "threads": threads,
                "median_ms": round(float(np.median(times_ms)), 4),
                "p95_ms": round(float(np.percentile(times_ms, 95)), 4),
                "cpu_ms_per_search": round(cpu_seconds * 1000 / repetitions, 4),
            }
            if paced:
                row["cpu_cores_at_realtime_pace"] = round(cpu_seconds / elapsed, 3)
            elif chunk_ms == 100 and threads in (max_threads, 4, 1):
                start = time.perf_counter()
                cpu_start = time.process_time()
                for repetition in range(16):
                    index.search(batches[repetition % len(batches)], 1)
                    time.sleep(
                        max(0, start + (repetition + 1) * 0.1 - time.perf_counter())
                    )
                row["cpu_cores_at_realtime_pace"] = round(
                    (time.process_time() - cpu_start) / (time.perf_counter() - start), 3
                )
            rows.append(row)
            print(json.dumps(row), flush=True)

wait_policy = os.environ.get("OMP_WAIT_POLICY", "default").lower()
suffix = "-paced" if args.paced_only else ""
output = args.output or study / f"faiss-threads-{wait_policy}{suffix}.json"
output.write_text(
    json.dumps(
        {"faiss": faiss.__version__, "wait_policy": wait_policy, "measurements": rows},
        indent=2,
    ),
    encoding="utf-8",
)
