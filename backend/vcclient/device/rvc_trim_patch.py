"""In-memory ONNX progressive context trimming patch for RVC vocoder models.

Retains the full embedder window for `TextEncoder` (`enc_p`), trims intermediate latent tensors
and `x_mask` before `Flow` to cover `Flow`'s left receptive field plus the decoder output window,
and slices both the `Flow` output (`z`) and `pitchf` right before `HiFi-GAN` (`dec`) so waveform
generation covers only the required chunk, crossfade, SOLA, and left-edge discard frames.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import onnx
from onnx import TensorProto, helper

from vcclient.logger import logger
from vcclient.voice_changer.voice_changer_const import CROSSFADE_SEC, SOLA_SEARCH_FRAME_SEC

# `ResidualCouplingBlock`: 4 coupling flows * 3 WN layers * padding=2 (kernel_size=5, dilation=1).
FLOW_LEFT_RECEPTIVE_FIELD_FRAMES = 24
# 1.8 frames * 160 samples/frame = 18 ms pre-ceil nominal left-edge discard margin at 16 kHz.
DECODER_NOMINAL_MARGIN_SAMPLES = 288
# INT32_MAX stays safe across both int32 and int64 ONNX Runtime execution providers.
_SLICE_END_INF = 2_147_483_647


@dataclass(frozen=True)
class RvcTrimPlan:
    """Frame counts (100 fps) for the three stages of an RVC synthesis graph."""

    enc_frames: int
    flow_frames: int
    dec_frames: int

    @property
    def is_trimmed(self) -> bool:
        return self.dec_frames < self.enc_frames


def calculate_rvc_trim_plan(
    chunk_sec: float,
    extra_frame_sec: float = 0.34,
    *,
    max_formant_shift: float = 0.0,
) -> RvcTrimPlan:
    """Calculate `(enc_frames, flow_frames, dec_frames)` matching `RVCPipeline._generate_inputs`."""
    input_sr = 16000
    embedder_hop_size = 160
    new_frame_size = int(round(chunk_sec * input_sr))
    crossfade_overlap_size = int(round(min(chunk_sec, CROSSFADE_SEC) * input_sr))
    sola_search_frame_size = int(round(SOLA_SEARCH_FRAME_SEC * input_sr))
    extra_frame_size = int(round(extra_frame_sec * input_sr))

    output_samples = new_frame_size + crossfade_overlap_size + sola_search_frame_size
    convert_size = output_samples + extra_frame_size
    hop_mod = convert_size % embedder_hop_size
    if hop_mod != 0:
        convert_size += embedder_hop_size - hop_mod

    embedder_frames = max(0, (convert_size - 80) // 320) * 2
    nominal_dec = (output_samples + DECODER_NOMINAL_MARGIN_SAMPLES + embedder_hop_size - 1) // embedder_hop_size
    if max_formant_shift > 0.0:
        output_frames = output_samples / float(embedder_hop_size)
        formant_dec = math.ceil(output_frames * (2.0 ** (max_formant_shift / 12.0)) + 1.0)
        dec_frames = max(nominal_dec, formant_dec)
    else:
        dec_frames = nominal_dec

    dec_frames = max(1, dec_frames)
    enc_frames = max(embedder_frames, dec_frames)
    flow_frames = min(enc_frames, dec_frames + FLOW_LEFT_RECEPTIVE_FIELD_FRAMES)
    return RvcTrimPlan(enc_frames=enc_frames, flow_frames=flow_frames, dec_frames=dec_frames)


def patch_rvc_model_for_progressive_trim(
    model_source: Path | str | bytes,
    trim_plan: RvcTrimPlan,
) -> tuple[Path | str | bytes, bool]:
    """Insert constant `Slice` nodes at `Flow`, `HiFi-GAN`, and `pitchf` boundaries in memory.

    Returns `(payload, was_trimmed)`. Returns `(model_source, False)` unchanged when trimming is
    not needed or the graph does not match standard RVC `enc_p.proj.weight` / `dec.conv_pre.weight`
    boundaries (e.g., Applio pre-trimmed graphs with a `rate` input or synthetic test graphs).
    """
    if not trim_plan.is_trimmed:
        return model_source, False

    if isinstance(model_source, bytes):
        model = onnx.load_model_from_string(model_source)
        model_name = "in-memory-model"
    else:
        path = Path(model_source)
        model_name = path.name
        model = onnx.load(str(path), load_external_data=False)

    graph = model.graph
    input_names = {inp.name for inp in graph.input}
    if "rate" in input_names:
        logger.debug("Skipping progressive trim patch for %s: graph already exposes 'rate' input.", model_name)
        return model_source, False

    nodes = graph.node
    proj_idxs = [i for i, n in enumerate(nodes) if "enc_p.proj.weight" in n.input]
    dec_idxs = [i for i, n in enumerate(nodes) if "dec.conv_pre.weight" in n.input]
    if len(proj_idxs) != 1 or len(dec_idxs) != 1 or proj_idxs[0] >= dec_idxs[0]:
        logger.debug(
            "Skipping progressive trim patch for %s: expected unique enc_p.proj/dec.conv_pre nodes (got %s, %s).",
            model_name,
            proj_idxs,
            dec_idxs,
        )
        return model_source, False

    proj_idx = proj_idxs[0]
    dec_idx = dec_idxs[0]
    proj_out = nodes[proj_idx].output[0]
    mul_idx = next(
        (i for i in range(proj_idx + 1, dec_idx) if nodes[i].op_type == "Mul" and proj_out in nodes[i].input),
        None,
    )
    if mul_idx is None:
        logger.debug("Skipping progressive trim patch for %s: no Mul node consuming enc_p.proj output.", model_name)
        return model_source, False

    mul_node = nodes[mul_idx]
    mask_name = mul_node.input[1] if mul_node.input[0] == proj_out else mul_node.input[0]
    init_names = {init.name for init in graph.initializer}
    if not mask_name or mask_name in init_names:
        logger.debug("Skipping progressive trim patch for %s: invalid x_mask tensor %r.", model_name, mask_name)
        return model_source, False

    if any(mask_name in node.input for node in nodes[dec_idx:]):
        logger.debug(
            "Skipping progressive trim patch for %s: x_mask %r is consumed inside decoder.", model_name, mask_name
        )
        return model_source, False

    inits = [
        helper.make_tensor("__vcforge_trim_dec_start", TensorProto.INT64, [1], [-trim_plan.dec_frames]),
        helper.make_tensor("__vcforge_trim_end", TensorProto.INT64, [1], [_SLICE_END_INF]),
        helper.make_tensor("__vcforge_trim_ax2", TensorProto.INT64, [1], [2]),
    ]

    if trim_plan.flow_frames < trim_plan.enc_frames:
        inits.append(helper.make_tensor("__vcforge_trim_flow_start", TensorProto.INT64, [1], [-trim_plan.flow_frames]))
        for node in nodes[proj_idx + 1 : dec_idx]:
            for inp_idx, inp_name in enumerate(node.input):
                if inp_name == proj_out:
                    node.input[inp_idx] = "__vcforge_trim_proj_sliced"
                elif inp_name == mask_name:
                    node.input[inp_idx] = "__vcforge_trim_mask_sliced"
        nodes.insert(
            proj_idx + 1,
            helper.make_node(
                "Slice",
                [mask_name, "__vcforge_trim_flow_start", "__vcforge_trim_end", "__vcforge_trim_ax2"],
                ["__vcforge_trim_mask_sliced"],
                name="__vcforge_trim_slice_mask",
            ),
        )
        nodes.insert(
            proj_idx + 1,
            helper.make_node(
                "Slice",
                [proj_out, "__vcforge_trim_flow_start", "__vcforge_trim_end", "__vcforge_trim_ax2"],
                ["__vcforge_trim_proj_sliced"],
                name="__vcforge_trim_slice_proj",
            ),
        )
        dec_idx += 2

    z_in = nodes[dec_idx].input[0]
    nodes[dec_idx].input[0] = "__vcforge_trim_z_sliced"
    nodes.insert(
        dec_idx,
        helper.make_node(
            "Slice",
            [z_in, "__vcforge_trim_dec_start", "__vcforge_trim_end", "__vcforge_trim_ax2"],
            ["__vcforge_trim_z_sliced"],
            name="__vcforge_trim_slice_z",
        ),
    )

    if "pitchf" in input_names:
        inits.append(helper.make_tensor("__vcforge_trim_ax1", TensorProto.INT64, [1], [1]))
        for node in nodes:
            for inp_idx, inp_name in enumerate(node.input):
                if inp_name == "pitchf":
                    node.input[inp_idx] = "__vcforge_trim_pitchf_sliced"
        nodes.insert(
            0,
            helper.make_node(
                "Slice",
                ["pitchf", "__vcforge_trim_dec_start", "__vcforge_trim_end", "__vcforge_trim_ax1"],
                ["__vcforge_trim_pitchf_sliced"],
                name="__vcforge_trim_slice_pitchf",
            ),
        )

    graph.initializer.extend(inits)
    onnx.checker.check_model(model)
    logger.info(
        "Applied progressive trim patch to %s (enc=%d, flow=%d, dec=%d)",
        model_name,
        trim_plan.enc_frames,
        trim_plan.flow_frames,
        trim_plan.dec_frames,
    )
    return model.SerializeToString(), True
