export type SessionStatus = 'stopped' | 'starting' | 'running';
export type BoostIndexDisabledReason = 'zero_ratio' | 'too_large' | 'unsupported';
export type InputMode = 'server' | 'client';
export type PitchEstimator = 'rmvpe' | 'fcpe' | 'astraf0';
export type EmbedderName = 'contentvec' | 'japanese-hubert-base';
export type EmbedderSelection = 'auto' | EmbedderName;

const EMBEDDER_LABELS: Record<EmbedderName, string> = {
  'contentvec': 'ContentVec',
  'japanese-hubert-base': 'Japanese HuBERT (rinna)',
};

export function isEmbedderName(value: unknown): value is EmbedderName {
  return typeof value === 'string' && Object.hasOwn(EMBEDDER_LABELS, value);
}

export function isEmbedderSelection(value: unknown): value is EmbedderSelection {
  return value === 'auto' || isEmbedderName(value);
}

export function formatEmbedderLabel(embedder: string | null): string | null {
  if (!embedder) return null;
  if (isEmbedderName(embedder)) return EMBEDDER_LABELS[embedder];
  return embedder;
}

export function embedderSelectOptions(
  autoLabel: string,
): Array<{ value: EmbedderSelection; label: string }> {
  return [
    { value: 'auto', label: autoLabel },
    { value: 'contentvec', label: EMBEDDER_LABELS.contentvec },
    { value: 'japanese-hubert-base', label: EMBEDDER_LABELS['japanese-hubert-base'] },
  ];
}

export interface ConfigurationSnapshot {
  inputMode: InputMode | null;
  passThrough: boolean | null;
  recording: boolean | null;
  inputGain: number | null;
  outputGain: number | null;
  inputDevice: number | null;
  inputDeviceChannel: number;
  outputDevice: number | null;
  monitorDevice: number | null;
  inputDeviceRate: number | null;
  outputDeviceRate: number | null;
  monitorDeviceRate: number | null;
  gpuDevice: number | null;
  inputDeviceExclusive: boolean;
  outputDeviceExclusive: boolean;
  monitorDeviceExclusive: boolean;
  highPassEnabled: boolean | null;
  highPassCutoff: number | null;
  lowPassEnabled: boolean | null;
  lowPassCutoff: number | null;
  noiseSuppressionEnabled: boolean | null;
  noiseGate: number | null;
  defaultChunkSeconds: number | null;
  extraSeconds: number | null;
  ioAnalysisEnabled: boolean | null;
  processAnalysisEnabled: boolean | null;
  performanceMonitorEnabled: boolean | null;
}

export interface ModelSettingsSnapshot {
  supportsPitch: boolean;
  hasIndex: boolean;
  inputPitch: number | null;
  pitch: number | null;
  formantShift: number | null;
  indexRatio: number | null;
  pitchEstimator: string | null;
  embedder: EmbedderSelection | null;
  metadataEmbedder?: string | null;
  embChannels?: 256 | 768 | null;
  chunkSeconds: number | null;
  boostMode: boolean;
}

export interface ModelEdits {
  inputPitch?: number;
  pitch?: number;
  formantShift?: number;
  indexRatio?: number;
  pitchEstimator?: PitchEstimator;
  chunkSeconds?: number;
  boostMode?: boolean;
}

export interface ConfigurationEdits {
  currentModelId?: string;
  inputMode?: InputMode;
  passThrough?: boolean;
  recording?: boolean;
  inputDevice?: number;
  inputDeviceChannel?: number;
  outputDevice?: number;
  monitorDevice?: number;
  inputDeviceRate?: number;
  outputDeviceRate?: number;
  monitorDeviceRate?: number;
  gpuDevice?: number;
  defaultChunkSeconds?: number | null;
  inputDeviceExclusive?: boolean;
  outputDeviceExclusive?: boolean;
  monitorDeviceExclusive?: boolean;
  extraSeconds?: number;
  ioAnalysisEnabled?: boolean;
  processAnalysisEnabled?: boolean;
  performanceMonitorEnabled?: boolean;
  inputGain?: number;
  outputGain?: number;
  noiseSuppressionEnabled?: boolean;
  noiseGate?: number;
  highPassEnabled?: boolean;
  lowPassEnabled?: boolean;
  highPassCutoff?: number;
  lowPassCutoff?: number;
}

export interface SessionLastError {
  code: string;
  message: string;
  details: Record<string, unknown>;
}

export interface SessionRuntimeSnapshot extends ConfigurationSnapshot {
  modelId: string;
  inputPitch: number | null;
  pitch: number | null;
  formantShift: number | null;
  indexRatio: number | null;
  pitchEstimator: string | null;
  chunkSeconds: number | null;
  boostMode: boolean;
}

export interface SessionStateSnapshot {
  status: SessionStatus;
  snapshot: SessionRuntimeSnapshot | null;
  lockedFields: string[];
  inputSampleRate: number | null;
  outputSampleRate: number | null;
  monitorSampleRate: number | null;
  boostIndexDisabledReason: BoostIndexDisabledReason | null;
  lastError: SessionLastError | null;
}

export interface SessionSnapshotPayload {
  model_id: string;
  input_pitch_shift: number;
  pitch_shift: number;
  formant_shift: number;
  index_ratio: number;
  chunk_sec: number;
  pitch_estimator: PitchEstimator;
  extra_frame_sec: number;
  boost_mode: boolean;
  compute_device_id: number;
  input_mode: InputMode;
  audio_input_device_index: number;
  audio_input_device_channel: number;
  audio_output_device_index: number;
  audio_monitor_device_index: number;
  audio_input_device_sample_rate: number;
  audio_output_device_sample_rate: number;
  audio_monitor_device_sample_rate: number;
  audio_input_wasapi_exclusive: boolean;
  audio_output_wasapi_exclusive: boolean;
  audio_monitor_wasapi_exclusive: boolean;
  input_gain: number;
  output_gain: number;
  enable_high_pass_filter: boolean;
  high_pass_filter_cutoff: number;
  enable_low_pass_filter: boolean;
  low_pass_filter_cutoff: number;
  enable_noise_suppression: boolean;
  noise_gate: number;
  pass_through: boolean;
  recording: boolean;
  enable_performance_monitor: boolean;
  realtime_process_status_enabled: boolean;
  realtime_output_status_enabled: boolean;
}

export interface ConfirmedConfiguration {
  currentModelId: string | null;
  settings: ConfigurationSnapshot;
  etag: string | null;
}

export interface ConfirmedSession {
  session: SessionStateSnapshot;
  etag: string | null;
}

export function displayNumber(value: number | null | undefined, unit = ''): string {
  return value === null || value === undefined ? '—' : `${value}${unit}`;
}
