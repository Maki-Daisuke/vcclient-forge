from collections.abc import Mapping
from typing import Any, NamedTuple, cast

from ..voice_changer_const import EmbedderSelection, EmbedderType


class ResolvedEmbedder(NamedTuple):
    embedder: EmbedderType
    metadata_embedder: str | None
    emb_output_layer: int
    use_final_proj: bool
    fallback: bool


VALID_EMBEDDERS: frozenset[str] = frozenset(
    {
        "contentvec",
        "japanese-hubert-base",
    }
)

VALID_EMBEDDER_SELECTIONS: frozenset[str] = frozenset(
    {
        "auto",
        "contentvec",
        "japanese-hubert-base",
    }
)

EMBEDDER_SUPPORTED_CHANNELS: dict[EmbedderType, frozenset[int]] = {
    "contentvec": frozenset({256, 768}),
    "japanese-hubert-base": frozenset({256, 768}),
}

_CONTENTVEC_ALIASES: frozenset[str] = frozenset(
    {
        "contentvec",
        "hubert",
        "hubert_base",
        "hubert-base",
        "hubert_base_l9fp",
        "hubert_base_l12",
    }
)

_JAPANESE_HUBERT_ALIASES: frozenset[str] = frozenset(
    {
        "japanese-hubert-base",
        "japanese_hubert_base",
        "hubert-base-japanese",
        "hubert_base_japanese",
        "rinna-hubert-base",
        "rinna_hubert_base",
        "hubert_base_japanese_l9fp",
        "hubert_base_japanese_l12",
    }
)

_LEGACY_256_EMBEDDERS: frozenset[str] = frozenset(
    {
        "hubert_base_l9fp",
        "hubert_base_japanese_l9fp",
    }
)

_LEGACY_768_EMBEDDERS: frozenset[str] = frozenset(
    {
        "hubert_base_l12",
        "hubert_base_japanese_l12",
    }
)

_CHANNEL_LAYER_CONFIGS: dict[int, tuple[int, bool]] = {
    256: (9, True),
    768: (12, False),
}


def _is_unspecified(value: object) -> bool:
    return value is None or (isinstance(value, str) and value.strip().lower() in ("", "none"))


def extract_checkpoint_embedder(cpt: Mapping[str, Any]) -> str | None:
    """Return the first specified embedder identifier from an RVC checkpoint."""
    sources: list[Mapping[str, Any]] = [cpt]
    params = cpt.get("params")
    if isinstance(params, Mapping):
        sources.append(params)

    for source in sources:
        for key in ("embedder_model", "embedder_name"):
            if key in source and not _is_unspecified(source[key]):
                value = source[key]
                if not isinstance(value, str):
                    raise ValueError(f"Invalid embedder metadata type: {type(value).__name__}")
                return value.strip()

    return None


def get_channel_layer_config(emb_channels: int) -> tuple[int, bool]:
    """Return ``(emb_output_layer, use_final_proj)`` for an RVC model channel count."""
    if emb_channels not in _CHANNEL_LAYER_CONFIGS:
        raise ValueError(f"Unsupported emb_channels: {emb_channels}")
    return _CHANNEL_LAYER_CONFIGS[emb_channels]


def infer_legacy_embedder_channels(raw_embedder: object) -> int | None:
    """Return implied channel count (256 or 768) when ``raw_embedder`` uses legacy ``_l9fp``/``_l12`` naming."""
    if not isinstance(raw_embedder, str):
        return None
    normalized = raw_embedder.strip().lower()
    if normalized in _LEGACY_256_EMBEDDERS:
        return 256
    if normalized in _LEGACY_768_EMBEDDERS:
        return 768
    return None


def normalize_embedder_alias(raw_embedder: object) -> str | None:
    """Normalize an Applio, ddpn, or legacy embedder identifier while preserving unknown strings."""
    if _is_unspecified(raw_embedder):
        return None
    if not isinstance(raw_embedder, str):
        raise ValueError(f"Unsupported embedder: {raw_embedder!r}")
    trimmed = raw_embedder.strip()
    normalized = trimmed.lower()
    if normalized in _CONTENTVEC_ALIASES:
        return "contentvec"
    if normalized in _JAPANESE_HUBERT_ALIASES:
        return "japanese-hubert-base"
    return trimmed


def resolve_rvc_embedder(raw_embedder: object, emb_channels: int) -> ResolvedEmbedder:
    """Resolve an embedder identifier and channel count to a runtime EmbedderType with ContentVec fallback."""
    try:
        output_layer, use_final_proj = get_channel_layer_config(emb_channels)
        metadata_embedder = normalize_embedder_alias(raw_embedder)
    except ValueError as exc:
        raise ValueError(f"Unsupported embedder: {raw_embedder!r} (emb_channels={emb_channels})") from exc

    if metadata_embedder is None:
        return ResolvedEmbedder("contentvec", None, output_layer, use_final_proj, fallback=False)

    if metadata_embedder in VALID_EMBEDDERS:
        canonical = cast(EmbedderType, metadata_embedder)
        if emb_channels in EMBEDDER_SUPPORTED_CHANNELS[canonical]:
            return ResolvedEmbedder(canonical, canonical, output_layer, use_final_proj, fallback=False)

    return ResolvedEmbedder("contentvec", metadata_embedder, output_layer, use_final_proj, fallback=True)


def resolve_effective_embedder(
    selection: str,
    metadata_embedder: str | None,
    emb_channels: int = 768,
) -> ResolvedEmbedder:
    """Resolve the active runtime embedder from user selection (``'auto'`` or override) and model metadata."""
    target: object = metadata_embedder if selection == "auto" else selection
    return resolve_rvc_embedder(target, emb_channels)


def ensure_embedder_supports_channels(selection: EmbedderSelection, emb_channels: int) -> None:
    """Validate that an explicit embedder selection supports the model's feature channel count."""
    get_channel_layer_config(emb_channels)
    if selection == "auto":
        return
    if selection not in VALID_EMBEDDERS:
        raise ValueError(f"Unknown embedder: {selection!r}")
    if emb_channels not in EMBEDDER_SUPPORTED_CHANNELS[selection]:
        raise ValueError(
            f"Embedder '{selection}' is incompatible with this model's {emb_channels}-channel architecture."
        )
