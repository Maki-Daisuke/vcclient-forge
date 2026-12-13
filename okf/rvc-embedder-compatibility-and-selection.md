---
type: design
title: "RVC Embedder Compatibility, Metadata Resolution & Per-Model Selection"
description: "Design and implementation record for channel-independent embedder selection ('auto', 'contentvec', 'japanese-hubert-base'), Applio/ddpn metadata preservation, dynamic runtime resolution, and planned Applio ONNX work."
tags: [rvc, embedder, contentvec, hubert, applio, onnx, metadata]
timestamp: 2026-12-13T00:00:00Z
---

# RVC Embedder Compatibility, Metadata Resolution & Per-Model Selection

> **Implementation Status Notice**:
> - **Implemented**:
>   - Channel-independent runtime ONNX embedder identifiers (`"contentvec"` via `modules/contentvec/contentvec-f.onnx` and `"japanese-hubert-base"` via `modules/rinna_hubert/rinna_hubert_base-f.onnx`), selecting output layer `9` (`units9`, `256`ch) or layer `12` (`unit12`, `768`ch) dynamically from the RVC model's `emb_channels`.
>   - Separation of three concerns in model storage and API: immutable model `emb_channels` (`256 | 768`), immutable ONNX `metadata_embedder` (`str | None`), and user `embedder` selection (`"auto"` default, `"contentvec"`, `"japanese-hubert-base"`), with actual runtime embedder resolution performed strictly when building `RVCPipeline`.
>   - Shared pure-Python metadata extraction and alias resolution in [`embedder_metadata.py`](../backend/vcclient/voice_changer/slot_manager/embedder_metadata.py) (`extract_checkpoint_embedder`, `normalize_embedder_alias`, `resolve_rvc_embedder`, `resolve_effective_embedder`) used across [`export2onnx.py`](../backend/vcclient/voice_changer/slot_manager/onnx_exporter/export2onnx.py), [`rvc_model_estimator.py`](../backend/vcclient/voice_changer/slot_manager/model_importer/rvc_model_estimator/rvc_model_estimator.py), [`model_catalog_manager.py`](../backend/vcclient/voice_changer/model_catalog/model_catalog_manager.py), and [`RVCPipeline`](../backend/vcclient/voice_changer/voice_change_manager/vc_pipelines/rvc_pipeline.py).
>   - Load-time diagnostic logging (`ContentvecOnnx.load_model` logs the ONNX filename, `embedder_type`, `layer`, and ORT providers; `RVCPipeline` logs `embedder`, `metadata_embedder`, resolved `embedder`, and `emb_channels`).
>   - Per-model embedder selection (`"auto"` / `"contentvec"` / `"japanese-hubert-base"`) via `POST /api/models` and `PUT /api/models/{model_id}` (`409 model_in_use` while `starting` or `running`), with unified lock ordering (`session_manager -> model_catalog -> settings_manager`) and the Model Advanced Settings (`詳細設定`) UI in [`Models.svelte`](../frontend/src/components/Models.svelte).
> - **Planned (Not Yet Implemented)**:
>   - Direct import and inference of Applio-exported `.onnx` models.
>   - Adding further Applio-ecosystem embedder models (such as Spin-v2) after verifying ONNX availability, channel support, inference compatibility, and packaging footprint.

---

## 1. Three-Axis Separation: `emb_channels`, `metadata_embedder`, and `embedder`

Historically, legacy `w-okada/voice-changer` combined embedder family and feature channel count into four enum values (`hubert_base_l9fp`, `hubert_base_l12`, `hubert_base_japanese_l9fp`, `hubert_base_japanese_l12`) and stored both auto-detected metadata and user overrides in one field. Because both [`contentvec-f.onnx` and `rinna_hubert_base-f.onnx`](../backend/vcclient/voice_changer/module_manager/module_manager.py) output `units9` (`256`ch) and `unit12` (`768`ch) from the same graph, conflating channel count with embedder choice created redundant enum variants, risked channel mismatches against the RVC `.onnx` input tensor, and made manual overrides irreversible.

Forge separates these into three orthogonal properties:

| Property | Persisted in `params.json` | Values | Source / Mutability |
| :--- | :---: | :--- | :--- |
| **`emb_channels`** | Yes (read-only cache) | `256` (RVC v1, layer 9 + `final_proj`) or `768` (RVC v2, layer 12) | Derived from the RVC `.onnx` input tensor / metadata; immutable |
| **`metadata_embedder`** | Yes (read-only cache) | `"contentvec"`, `"japanese-hubert-base"`, raw unknown string (e.g. `"spin-v2"`), or `null` | Derived from the RVC `.onnx` metadata; immutable |
| **`embedder`** | Yes (mutable setting) | `"auto"` (default), `"contentvec"`, `"japanese-hubert-base"` | User selection via `POST /api/models` or `PUT /api/models/{model_id}`; resolved at execution time when building `RVCPipeline` |

### Supported Runtime Embedders

[`EmbedderManager`](../backend/vcclient/voice_changer/voice_change_manager/embedders/embedder_manager.py) maps `EmbedderType` to its ONNX file while choosing `layer = 9` (`256`ch) or `layer = 12` (`768`ch) from `emb_channels`:

| `EmbedderType` | UI Label (`settings.ts`) | Module ONNX Path | Supported `emb_channels` |
| :--- | :--- | :--- | :---: |
| `contentvec` | `ContentVec` | `modules/contentvec/contentvec-f.onnx` | `256`, `768` |
| `japanese-hubert-base` | `Japanese HuBERT (rinna)` | `modules/rinna_hubert/rinna_hubert_base-f.onnx` | `256`, `768` |

`EMBEDDER_SUPPORTED_CHANNELS` in [`embedder_metadata.py`](../backend/vcclient/voice_changer/slot_manager/embedder_metadata.py) records supported channel sets per embedder so future embedders that only provide `768`-channel weights can be validated against the RVC `.onnx` model's `emb_channels` without altering the schema.

---

## 2. Checkpoint Metadata Resolution & Dynamic Runtime Fallback

[`embedder_metadata.py`](../backend/vcclient/voice_changer/slot_manager/embedder_metadata.py) centralizes extraction, normalization, and resolution:

1. **Checkpoint Extraction (`extract_checkpoint_embedder`)**:
   - Inspects the checkpoint mapping at the top level and under `cpt["params"]`, reading `embedder_model` (Applio) and `embedder_name` (ddpn) while treating `None`, `""`, and `"none"` as unspecified.
2. **Alias Normalization (`normalize_embedder_alias`)**:
   - Maps ContentVec and legacy aliases (`"contentvec"`, `"hubert"`, `"hubert_base"`, `"hubert-base"`, `"hubert_base_l9fp"`, `"hubert_base_l12"`) to `"contentvec"`.
   - Maps Japanese HuBERT and legacy aliases (`"japanese-hubert-base"`, `"japanese_hubert_base"`, `"hubert-base-japanese"`, `"hubert_base_japanese"`, `"rinna-hubert-base"`, `"rinna_hubert_base"`, `"hubert_base_japanese_l9fp"`, `"hubert_base_japanese_l12"`) to `"japanese-hubert-base"`.
   - Preserves unrecognized identifiers (such as `"spin-v2"`) verbatim.
3. **Export & Estimation (`export2onnx.py`, `rvc_model_estimator.py`)**:
   - During `.pth -> .onnx` export, known embedders are written as `"contentvec"` or `"japanese-hubert-base"` alongside `embChannels`, `embOutputLayer`, and `useFinalProj`; unrecognized embedder names log a warning and are preserved verbatim in `metadata["embedder"]`.
   - During ONNX estimation (`onnx_v2_x` / `onnx_v3_x`), `estimate_rvc_model()` validates fixed `feats` input channel dimensions against `{256, 768}` (rejecting unsupported fixed sizes such as `512` at import/estimation time and falling back to metadata completion only when the input dimension is dynamic), checks consistency against metadata and legacy `_l9fp` / `_l12` suffixes when present, and returns `embedder="auto"`, `metadata_embedder`, and `emb_channels`.
4. **Runtime Resolution (`resolve_effective_embedder`)**:
   - When `embedder != "auto"`, uses the explicit selection; when `embedder == "auto"`, uses `metadata_embedder` (defaulting to `"contentvec"` if `None`).
   - If the target identifier is unsupported (e.g. `"spin-v2"`), [`RVCPipeline`](../backend/vcclient/voice_changer/voice_change_manager/vc_pipelines/rvc_pipeline.py) logs a warning and falls back to `"contentvec"` at pipeline construction time. Because fallback resolution occurs only at execution time and is never written to `params.json`, models left on `"auto"` automatically pick up native support in future Forge releases, and users who test an explicit override can revert to `"auto"` at any time without losing `metadata_embedder`.

### Legacy `params.json` Migration

When scanning pre-`"auto"` catalog entries or migrating legacy numeric slots (`model_dir/<0..198>/`), [`model_catalog_manager.py`](../backend/vcclient/voice_changer/model_catalog/model_catalog_manager.py) inspects the `.onnx` file once, populates `metadata_embedder` and `emb_channels`, and normalizes the old `embedder` string: entries matching the model's metadata default (or containing an unrecognized identifier) migrate to `"auto"`, whereas entries where the user had explicitly chosen a different supported embedder preserve that override. If the `.onnx` file cannot be read during a scan, fallback estimates are used only in memory and migration is not persisted to `params.json` until ONNX inspection succeeds on a subsequent scan.

---

## 3. Per-Model Selection API & UI Constraints

- **Backend API (`POST /api/models`, `PUT /api/models/{model_id}`)**: Accepts `embedder` as `"auto" | "contentvec" | "japanese-hubert-base"` (defaulting to `"auto"` on import; omitting `embedder` in `ModelUpdate` leaves the current setting unchanged, while passing `"auto"` resets an override back to metadata-driven selection). Channel compatibility is verified against the `.onnx` model's `emb_channels` (`422 validation_error` on mismatch). To prevent lock-inversion deadlocks against concurrent `PUT /api/session` startup and keep active-session checks atomic with persistence, `update_model()` and `delete_model()` acquire `session_lifecycle_lock()` before `model_catalog_manager._lock` (`session_manager -> model_catalog -> settings_manager`), returning `409 model_in_use` if `embedder` changes while the model is `starting` or `running`.
- **Frontend UI (`詳細設定` / Advanced Settings)**: [`Models.svelte`](../frontend/src/components/Models.svelte) displays the explicit override (or declared `metadata_embedder` when set to `"auto"`) on model tags and offers `自動` (`Auto`), `ContentVec`, and `Japanese HuBERT (rinna)` inside the dialog (disabled while audio is active).

---

## 4. Planned Work (Not Yet Implemented)

1. **Direct Applio `.onnx` Import & Inference**: Extend [`rvc_model_estimator.py`](../backend/vcclient/voice_changer/slot_manager/model_importer/rvc_model_estimator/rvc_model_estimator.py) and inference handling so ONNX models exported directly by Applio can be imported and run without `.pth` re-export or Forge-specific metadata wrappers.
2. **Additional Applio-Ecosystem Embedders**: Evaluate adding widely used external embedders (e.g., Spin-v2) in ONNX format after verifying upstream model availability, channel support (`256` vs `768`), runtime latency across supported EPs, and impact on the [`sub-2gb` packaging budget](./sub-2gb-portable-distribution-and-packaging.md).
