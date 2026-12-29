"""Build-time downloader and ONNX exporter for AstraF0 (MIT License).

Standalone build script that does not import `vcclient`, keeping the backend
runtime completely free of AstraF0 download/export code and PyTorch imports.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import uuid
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

ASTRAF0_VERSION = "0.1.0"
ASTRAF0_WHEEL_URL = (
    "https://files.pythonhosted.org/packages/4e/17/"
    "c8efac2d278a82d16c3d2e4759de2d65d82c37897708acf37d305d90c46a/"
    "astraf0-0.1.0-py3-none-any.whl"
)
ASTRAF0_WHEEL_SHA256 = "fe82b5e0c1360f4ec082fed373edc09a50da0b92db61c9003019b6aa7c0b28a5"
ASTRAF0_WEIGHTS_MEMBER = "astraf0/astraf0.pt"
ASTRAF0_EXPORT_RECIPE = "v1"

ASTRAF0_SAMPLE_RATE = 16000
ASTRAF0_HOP_SAMPLES = 160
ASTRAF0_N_FFT = 1024
ASTRAF0_N_MELS = 128
ASTRAF0_F_MIN = 20.0
ASTRAF0_F_MAX = 8000.0
ASTRAF0_F0_MIN = 32.7
ASTRAF0_F0_MAX = 1975.5
ASTRAF0_THRESHOLD = 0.06
ASTRAF0_MIN_SAMPLES = 1600


def build_slaney_mel_filterbank(
    n_freqs: int = ASTRAF0_N_FFT // 2 + 1,
    f_min: float = ASTRAF0_F_MIN,
    f_max: float = ASTRAF0_F_MAX,
    n_mels: int = ASTRAF0_N_MELS,
    sample_rate: int = ASTRAF0_SAMPLE_RATE,
) -> np.ndarray:
    """Compute Slaney-scaled/Slaney-normalized mel filterbank `[n_freqs, n_mels]` matching torchaudio."""
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0

    def hz_to_mel(hz: float) -> float:
        if hz >= min_log_hz:
            return min_log_mel + math.log(hz / min_log_hz) / logstep
        return hz / f_sp

    def mel_to_hz(mel: np.ndarray) -> np.ndarray:
        hz = f_sp * mel
        log_mask = mel >= min_log_mel
        hz[log_mask] = min_log_hz * np.exp(logstep * (mel[log_mask] - min_log_mel))
        return hz

    m_pts = np.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2, dtype=np.float64)
    f_pts = mel_to_hz(m_pts)
    f_diff = f_pts[1:] - f_pts[:-1]
    all_freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs, dtype=np.float64)
    slopes = f_pts[np.newaxis, :] - all_freqs[:, np.newaxis]

    down_slopes = (-1.0 * slopes[:, :-2]) / f_diff[:-1][np.newaxis, :]
    up_slopes = slopes[:, 2:] / f_diff[1:][np.newaxis, :]
    fb = np.maximum(0.0, np.minimum(down_slopes, up_slopes))
    enorm = 2.0 / (f_pts[2 : n_mels + 2] - f_pts[:n_mels])
    fb *= enorm[np.newaxis, :]
    return fb.astype(np.float32)


def build_astraf0_export_model(state_dict: dict[str, Any] | None = None) -> Any:
    """Instantiate the PyTorch AstraF0 export graph mirroring KdaiP/AstraF0 without torchaudio."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    class _MelFrontend(nn.Module):
        window: torch.Tensor
        filters: torch.Tensor

        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("window", torch.hann_window(ASTRAF0_N_FFT), persistent=False)
            self.register_buffer("filters", torch.from_numpy(build_slaney_mel_filterbank()), persistent=False)

        def forward(self, audio: torch.Tensor) -> torch.Tensor:
            spec = torch.stft(
                audio,
                ASTRAF0_N_FFT,
                ASTRAF0_HOP_SAMPLES,
                window=self.window,
                center=True,
                pad_mode="reflect",
                return_complex=False,
            )
            real = spec[..., 0]
            imag = spec[..., 1]
            magnitude = (real.square() + imag.square() + 1e-6).sqrt()
            mel = magnitude.transpose(-2, -1) @ self.filters
            return mel.transpose(-2, -1).clamp_min(1e-5).log()

    class _Stem(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(1, 8, (5, 3), stride=(2, 1), padding=(2, 1))
            self.proj = nn.Conv1d(8 * 64, 160, 1)
            self.norm = nn.LayerNorm(160)

        def forward(self, mel: torch.Tensor) -> torch.Tensor:
            x = F.silu(self.conv(mel[:, None]))
            x = self.proj(x.flatten(1, 2))
            return self.norm(x.transpose(1, 2)).transpose(1, 2)

    class _RMSNorm(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))
            self.eps = float(torch.finfo(torch.float32).eps)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

    class _SwiGLU(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            value, gate = x.chunk(2, dim=-1)
            return value * F.silu(gate)

    class _LYNXNet2Block(nn.Module):
        def __init__(self, dim: int = 160) -> None:
            super().__init__()
            self.norm = _RMSNorm(dim)
            self.depthwise_conv = nn.Conv1d(dim, dim, 31, padding=15, groups=dim)
            self.ffn = nn.Sequential(
                nn.Linear(dim, 2 * dim),
                _SwiGLU(),
                nn.Linear(dim, 2 * dim),
                _SwiGLU(),
                nn.Linear(dim, dim),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.depthwise_conv(self.norm(x).transpose(1, 2))
            return x + self.ffn(h.transpose(1, 2))

    class _PitchNetwork(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stem = _Stem()
            self.encoder = nn.Sequential(*(_LYNXNet2Block() for _ in range(4)))
            self.up = nn.ConvTranspose1d(160, 160, 4, stride=4, groups=160)
            self.full = nn.Sequential(
                _LYNXNet2Block(),
                _LYNXNet2Block(),
                _LYNXNet2Block(),
                nn.LayerNorm(160),
            )
            self.output = nn.Linear(160, 360)

        def forward(self, mel: torch.Tensor) -> torch.Tensor:
            x = self.stem(mel)
            frames = x.size(-1)
            # Replicate-pad right by (4 - frames % 4) % 4 using ONNX-friendly fixed max-3 tail repeat + slice.
            pad_right = (4 - (frames % 4)) % 4
            last = x[..., -1:]
            x_ext = torch.cat([x, last, last, last], dim=-1)
            padded = x_ext[..., : frames + pad_right]
            low = F.avg_pool1d(padded, 4)
            low = self.encoder(low.transpose(1, 2))
            x = x + self.up(low.transpose(1, 2))[..., :frames]
            return self.output(self.full(x.transpose(1, 2)))

    class _AstraF0ExportModel(nn.Module):
        cents: torch.Tensor
        offsets: torch.Tensor

        def __init__(self) -> None:
            super().__init__()
            self.mel = _MelFrontend()
            self.network = _PitchNetwork()
            cents = torch.linspace(
                1200.0 * math.log2(ASTRAF0_F0_MIN / 10.0),
                1200.0 * math.log2(ASTRAF0_F0_MAX / 10.0),
                360,
            )
            self.register_buffer("cents", cents, persistent=False)
            self.register_buffer("offsets", torch.arange(-4, 5, dtype=torch.long), persistent=False)

        def forward(self, waveform: torch.Tensor) -> torch.Tensor:
            mel = self.mel(waveform)
            logits = self.network(mel)
            prob = logits.float().sigmoid()
            confidence, peak = prob.max(dim=-1)
            indices = peak[..., None] + self.offsets
            bins = indices.clamp(0, 359)
            weights = prob.gather(-1, bins) * (indices == bins).to(prob.dtype)
            cents = (weights * self.cents[bins]).sum(-1) / weights.sum(-1).clamp_min(1e-8)
            hz = 10.0 * torch.exp(cents * (math.log(2.0) / 1200.0))
            return torch.where(confidence > ASTRAF0_THRESHOLD, hz, torch.zeros_like(hz))

    model = _AstraF0ExportModel()
    if state_dict is not None:
        model.network.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def export_astraf0_state_dict_to_onnx(state_dict: dict[str, Any], output_path: Path) -> Path:
    """Export an AstraF0 `PitchNetwork` state dict to a validated dynamic-shape FP32 ONNX file."""
    import onnx
    import torch

    model = build_astraf0_export_model(state_dict)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.{uuid.uuid4().hex}.tmp")
    dummy_audio = torch.zeros((1, 16000), dtype=torch.float32)
    try:
        with torch.inference_mode():
            torch.onnx.export(
                model,
                (dummy_audio,),
                str(tmp_path),
                input_names=["waveform"],
                output_names=["f0_hz"],
                dynamic_axes={
                    "waveform": {1: "samples"},
                    "f0_hz": {1: "frames"},
                },
                opset_version=18,
                dynamo=False,
            )
        onnx_model = onnx.load(str(tmp_path))
        onnx.checker.check_model(onnx_model)
        os.replace(tmp_path, output_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
    return output_path


def download_and_extract_astraf0_wheel(wheel_path: Path | None = None) -> bytes:
    """Read (or download) the pinned AstraF0 PyPI wheel, verify SHA-256, and return `astraf0.pt` bytes."""
    if wheel_path is not None:
        wheel_bytes = wheel_path.read_bytes()
    else:
        import requests

        print(f"Downloading AstraF0 v{ASTRAF0_VERSION} wheel from PyPI...", flush=True)
        response = requests.get(ASTRAF0_WHEEL_URL, timeout=(15.0, 120.0))
        response.raise_for_status()
        wheel_bytes = response.content

    actual_sha256 = hashlib.sha256(wheel_bytes).hexdigest()
    if actual_sha256 != ASTRAF0_WHEEL_SHA256:
        raise ValueError(f"AstraF0 wheel SHA-256 mismatch: expected {ASTRAF0_WHEEL_SHA256}, got {actual_sha256}")

    with zipfile.ZipFile(io.BytesIO(wheel_bytes)) as archive:
        return archive.read(ASTRAF0_WEIGHTS_MEMBER)


def _meta_path_for(output_path: Path) -> Path:
    return output_path.with_name(f"{output_path.name}.meta.json")


def is_astraf0_onnx_up_to_date(output_path: Path) -> bool:
    meta_path = _meta_path_for(output_path)
    if not output_path.is_file() or output_path.stat().st_size == 0 or not meta_path.is_file():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return False
    return (
        meta.get("version") == ASTRAF0_VERSION
        and meta.get("wheel_sha256") == ASTRAF0_WHEEL_SHA256
        and meta.get("recipe") == ASTRAF0_EXPORT_RECIPE
    )


def ensure_astraf0_onnx(output_path: Path, *, wheel_path: Path | None = None) -> Path:
    """Ensure `output_path` contains the verified ONNX export for the pinned AstraF0 release."""
    if is_astraf0_onnx_up_to_date(output_path):
        print(f"AstraF0 ONNX already up to date: {output_path}", flush=True)
        return output_path

    import torch

    weights_bytes = download_and_extract_astraf0_wheel(wheel_path=wheel_path)
    state_dict = torch.load(io.BytesIO(weights_bytes), map_location="cpu", weights_only=True)
    export_astraf0_state_dict_to_onnx(state_dict, output_path)

    meta = {
        "version": ASTRAF0_VERSION,
        "wheel_sha256": ASTRAF0_WHEEL_SHA256,
        "recipe": ASTRAF0_EXPORT_RECIPE,
    }
    meta_path = _meta_path_for(output_path)
    meta_tmp = meta_path.with_name(f".{meta_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        meta_tmp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        os.replace(meta_tmp, meta_path)
    finally:
        if meta_tmp.exists():
            try:
                meta_tmp.unlink(missing_ok=True)
            except OSError:
                pass
    print(f"Exported AstraF0 v{ASTRAF0_VERSION} ONNX model to {output_path}", flush=True)
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download AstraF0 wheel weights and export to ONNX.")
    parser.add_argument("--output", type=Path, required=True, help="Destination path for astraf0.onnx")
    parser.add_argument("--wheel-path", type=Path, default=None, help="Optional local path to astraf0 wheel")
    args = parser.parse_args(argv)
    ensure_astraf0_onnx(args.output, wheel_path=args.wheel_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
