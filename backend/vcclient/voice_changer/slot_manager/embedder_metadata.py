from collections.abc import Mapping
from typing import Any, NamedTuple, cast

from ..voice_changer_const import EmbedderType


class ResolvedEmbedder(NamedTuple):
    embedder: EmbedderType
    emb_output_layer: int
    use_final_proj: bool
    fallback: bool


VALID_EMBEDDERS: frozenset[str] = frozenset(
    {
        "hubert_base_l9fp",
        "hubert_base_l12",
        "hubert_base_japanese_l9fp",
        "hubert_base_japanese_l12",
    }
)

_CONTENTVEC_ALIASES: frozenset[str] = frozenset(
    {
        "",
        "none",
        "contentvec",
        "hubert",
        "hubert_base",
        "hubert-base",
    }
)

_JAPANESE_HUBERT_ALIASES: frozenset[str] = frozenset(
    {
        "hubert-base-japanese",
        "hubert_base_japanese",
        "japanese-hubert-base",
        "japanese_hubert_base",
        "rinna_hubert_base",
        "rinna-hubert-base",
    }
)

_CHANNEL_CONFIGS: dict[int, tuple[int, bool, dict[str, EmbedderType]]] = {
    256: (
        9,
        True,
        {
            "contentvec": "hubert_base_l9fp",
            "japanese": "hubert_base_japanese_l9fp",
        },
    ),
    768: (
        12,
        False,
        {
            "contentvec": "hubert_base_l12",
            "japanese": "hubert_base_japanese_l12",
        },
    ),
}

_CANONICAL_BY_CHANNEL: dict[int, frozenset[str]] = {
    256: frozenset({"hubert_base_l9fp", "hubert_base_japanese_l9fp"}),
    768: frozenset({"hubert_base_l12", "hubert_base_japanese_l12"}),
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


def resolve_rvc_embedder(raw_embedder: object, emb_channels: int) -> ResolvedEmbedder:
    """Resolve an Applio, ddpn, or canonical embedder name, falling back to ContentVec if unknown."""
    if emb_channels not in _CHANNEL_CONFIGS:
        raise ValueError(f"Unsupported embedder: {raw_embedder!r} (emb_channels={emb_channels})")

    output_layer, use_final_proj, family_map = _CHANNEL_CONFIGS[emb_channels]

    if raw_embedder is None:
        return ResolvedEmbedder(family_map["contentvec"], output_layer, use_final_proj, fallback=False)

    if not isinstance(raw_embedder, str):
        raise ValueError(f"Unsupported embedder: {raw_embedder!r} (emb_channels={emb_channels})")

    normalized = raw_embedder.strip().lower()
    if normalized in _CONTENTVEC_ALIASES:
        return ResolvedEmbedder(family_map["contentvec"], output_layer, use_final_proj, fallback=False)
    if normalized in _JAPANESE_HUBERT_ALIASES:
        return ResolvedEmbedder(family_map["japanese"], output_layer, use_final_proj, fallback=False)
    if normalized in _CANONICAL_BY_CHANNEL[emb_channels]:
        return ResolvedEmbedder(cast(EmbedderType, normalized), output_layer, use_final_proj, fallback=False)

    return ResolvedEmbedder(family_map["contentvec"], output_layer, use_final_proj, fallback=True)


def get_embedder_channels(embedder: EmbedderType) -> int:
    """Return the expected feature channel count (256 or 768) for a canonical embedder."""
    for channels, members in _CANONICAL_BY_CHANNEL.items():
        if embedder in members:
            return channels
    raise ValueError(f"Unknown embedder: {embedder!r}")
