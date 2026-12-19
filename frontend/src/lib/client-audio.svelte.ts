import { websocketUrl } from './api';
import captureUrl from './audio-capture.worklet.js?url';

type SinkAudioContext = AudioContext & { setSinkId?: (id: string) => Promise<void> };
type BrowserAudioOption = 'echoCancellation' | 'noiseSuppression' | 'autoGainControl';

interface PlaybackTarget {
  context: AudioContext;
  gainNode: GainNode;
  sources: Set<AudioBufferSourceNode>;
  nextPlayback: number;
  prerollNeeded: boolean;
}

function isDuplicateMonitorSink(outputId: string, monitorId: string): boolean {
  return Boolean(monitorId) && (monitorId === outputId || (outputId === '' && monitorId === 'default'));
}

const browserAudioStorageKey = 'vcclient-forge.browser-audio.v1';
const clientGainStorageKey = 'vcclient-forge.client-gain.v1';
const minOutputPrerollSec = 0.02;
const outputPrerollChunkRatio = 0.1;

export interface ClientStreamCallbacks {
  onFailure: (error: Error) => void;
  onSuperseded?: () => void;
  onClosed?: () => void;
}

function loadClientGains(): { inputGain: number; outputGain: number } {
  try {
    const value: unknown = JSON.parse(localStorage.getItem(clientGainStorageKey) ?? 'null');
    if (value && typeof value === 'object' && !Array.isArray(value)) {
      const stored = value as Record<string, unknown>;
      const gain = (v: unknown) => typeof v === 'number' && Number.isFinite(v) && v >= 0 && v <= 10 ? v : 1;
      return { inputGain: gain(stored.inputGain), outputGain: gain(stored.outputGain) };
    }
  } catch { /* Use defaults if storage is unavailable or invalid. */ }
  return { inputGain: 1, outputGain: 1 };
}

function loadBrowserAudioOptions(): Record<BrowserAudioOption, boolean> {
  try {
    const value: unknown = JSON.parse(localStorage.getItem(browserAudioStorageKey) ?? 'null');
    if (value && typeof value === 'object' && !Array.isArray(value)) {
      const stored = value as Record<string, unknown>;
      return {
        echoCancellation: stored.echoCancellation === true,
        noiseSuppression: stored.noiseSuppression === true,
        autoGainControl: stored.autoGainControl === true,
      };
    }
  } catch { /* Storage may be unavailable or contain invalid data. */ }
  return { echoCancellation: false, noiseSuppression: false, autoGainControl: false };
}

export class ClientAudio {
  inputs = $state<MediaDeviceInfo[]>([]);
  outputs = $state<MediaDeviceInfo[]>([]);
  inputId = $state('');
  outputId = $state('');
  monitorId = $state('');
  private options = $state(loadBrowserAudioOptions());
  private gains = $state(loadClientGains());
  private inputGainNode: GainNode | null = null;
  private context: AudioContext | null = null;
  private monitorContext: AudioContext | null = null;
  private stream: MediaStream | null = null;
  private socket: WebSocket | null = null;
  private capture: AudioWorkletNode | null = null;
  private inputAnalyser: AnalyserNode | null = null;
  private outputAnalyser: AnalyserNode | null = null;
  private readonly inputSamples = new Float32Array(2048);
  private readonly outputSamples = new Float32Array(2048);
  private outputPlayback: PlaybackTarget | null = null;
  private monitorPlayback: PlaybackTarget | null = null;
  private generation = 0;

  get canSelectOutput() {
    return typeof AudioContext !== 'undefined' && typeof (AudioContext.prototype as SinkAudioContext).setSinkId === 'function';
  }

  get echoCancellation() { return this.options.echoCancellation; }
  get noiseSuppression() { return this.options.noiseSuppression; }
  get autoGainControl() { return this.options.autoGainControl; }
  get inputGain() { return this.gains.inputGain; }
  get outputGain() { return this.gains.outputGain; }

  setGain(key: 'inputGain' | 'outputGain', value: number) {
    if (!Number.isFinite(value) || value < 0 || value > 10 || (key === 'inputGain' && this.autoGainControl)) return;
    this.gains = { ...this.gains, [key]: value };
    if (key === 'inputGain') {
      if (this.inputGainNode) this.inputGainNode.gain.value = value;
    } else {
      if (this.outputPlayback) this.outputPlayback.gainNode.gain.value = value;
      if (this.monitorPlayback) this.monitorPlayback.gainNode.gain.value = value;
    }
    try { localStorage.setItem(clientGainStorageKey, JSON.stringify(this.gains)); }
    catch { /* Keep the current page usable if browser storage is unavailable. */ }
  }

  supportsOption(option: BrowserAudioOption) {
    return navigator.mediaDevices?.getSupportedConstraints?.()[option] === true;
  }

  setOption(option: BrowserAudioOption, value: boolean) {
    if (value && !this.supportsOption(option)) return;
    this.options = { ...this.options, [option]: value };
    try { localStorage.setItem(browserAudioStorageKey, JSON.stringify(this.options)); }
    catch { /* Keep the current page usable if browser storage is unavailable. */ }
  }

  async refreshDevices() {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    const devices = await navigator.mediaDevices.enumerateDevices();
    this.inputs = devices.filter(device => device.kind === 'audioinput' && device.deviceId);
    this.outputs = devices.filter(device => device.kind === 'audiooutput' && device.deviceId);
    if (this.inputs.length > 0 && this.inputId && !this.inputs.some(device => device.deviceId === this.inputId)) {
      this.inputId = '';
    }
    if (this.outputs.length > 0) {
      if (this.outputId && !this.outputs.some(device => device.deviceId === this.outputId)) {
        this.outputId = '';
      }
      if (this.monitorId && (!this.outputs.some(device => device.deviceId === this.monitorId) || isDuplicateMonitorSink(this.outputId, this.monitorId))) {
        this.monitorId = '';
      }
    }
  }

  async requestDevices() {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error('Audio capture is unavailable in this browser.');
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    try { await this.refreshDevices(); }
    finally { stream.getTracks().forEach(track => track.stop()); }
  }

  readMeters(): { input: number; output: number; outputBuffer: number } | null {
    const context = this.context;
    const outputPlayback = this.outputPlayback;
    if (!context || context.state !== 'running' || !this.inputAnalyser || !this.outputAnalyser || !outputPlayback) return null;
    const rms = (analyser: AnalyserNode, samples: Float32Array<ArrayBuffer>) => {
      analyser.getFloatTimeDomainData(samples);
      let sum = 0;
      for (const sample of samples) sum += sample * sample;
      return Math.sqrt(sum / samples.length);
    };
    return {
      input: rms(this.inputAnalyser, this.inputSamples),
      output: rms(this.outputAnalyser, this.outputSamples),
      outputBuffer: Math.max(0, outputPlayback.nextPlayback - context.currentTime),
    };
  }

  private async setContextSink(context: AudioContext, sinkId: string): Promise<void> {
    const setSinkId = (context as SinkAudioContext).setSinkId;
    if (typeof setSinkId !== 'function') throw new Error('Selecting an output device is not supported by this browser.');
    await setSinkId.call(context, sinkId);
  }

  private schedulePlayback(
    target: PlaybackTarget,
    samples: Float32Array<ArrayBuffer>,
    outputRate: number,
    hasSignal: boolean,
    tailHasSignal: boolean,
  ): void {
    const { context } = target;
    if (target.nextPlayback - context.currentTime > 1) {
      for (const source of target.sources) source.stop();
      target.sources.clear();
      target.nextPlayback = 0;
      target.prerollNeeded = true;
    }
    const buffer = context.createBuffer(1, samples.length, outputRate);
    buffer.copyToChannel(samples, 0);
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.connect(target.gainNode);
    source.onended = () => target.sources.delete(source);
    target.sources.add(source);
    if (hasSignal && target.prerollNeeded) {
      const prerollSec = Math.max(minOutputPrerollSec, buffer.duration * outputPrerollChunkRatio);
      target.nextPlayback = Math.max(target.nextPlayback, context.currentTime + prerollSec);
    } else {
      target.nextPlayback = Math.max(target.nextPlayback, context.currentTime);
    }
    target.prerollNeeded = !tailHasSignal;
    source.start(target.nextPlayback);
    target.nextPlayback += buffer.duration;
  }

  private stopPlayback(target: PlaybackTarget | null): void {
    if (!target) return;
    target.gainNode.disconnect();
    for (const source of target.sources) source.stop();
    target.sources.clear();
    target.nextPlayback = 0;
    target.prerollNeeded = true;
  }

  async prepareCapture(inputRate: number): Promise<void> {
    this.stop();
    if (!navigator.mediaDevices?.getUserMedia || typeof AudioContext === 'undefined') {
      throw new Error('Audio capture is unavailable in this browser.');
    }
    if ((this.options.echoCancellation && !this.supportsOption('echoCancellation'))
      || (this.options.noiseSuppression && !this.supportsOption('noiseSuppression'))
      || (this.options.autoGainControl && !this.supportsOption('autoGainControl'))) {
      throw new Error('The browser does not support the selected audio processing.');
    }
    if (isDuplicateMonitorSink(this.outputId, this.monitorId)) {
      throw new Error('The monitor device must be different from the output device.');
    }
    const generation = ++this.generation;
    const context = new AudioContext({ sampleRate: inputRate, latencyHint: 'interactive' });
    this.context = context;
    const monitorContext = this.monitorId ? new AudioContext({ latencyHint: 'interactive' }) : null;
    this.monitorContext = monitorContext;
    try {
      if (context.sampleRate !== inputRate) throw new Error('The browser does not support the required input sample rate.');
      if (this.outputId) await this.setContextSink(context, this.outputId);
      if (monitorContext && this.monitorId) await this.setContextSink(monitorContext, this.monitorId);
      if (generation !== this.generation) return;
      const stream = await navigator.mediaDevices.getUserMedia({ audio: {
        ...(this.inputId ? { deviceId: { exact: this.inputId } } : {}), channelCount: 1,
        echoCancellation: this.options.echoCancellation ? { exact: true } : false,
        noiseSuppression: this.options.noiseSuppression ? { exact: true } : false,
        autoGainControl: this.options.autoGainControl ? { exact: true } : false,
      } });
      if (generation !== this.generation) { stream.getTracks().forEach(track => track.stop()); return; }
      this.stream = stream;
      const trackSettings = stream.getAudioTracks()[0]?.getSettings();
      if ((this.options.echoCancellation && trackSettings?.echoCancellation === false)
        || (this.options.noiseSuppression && trackSettings?.noiseSuppression === false)
        || (this.options.autoGainControl && trackSettings?.autoGainControl === false)) {
        throw new Error('The microphone could not enable the requested audio processing.');
      }
      await this.refreshDevices();
      await context.audioWorklet.addModule(captureUrl);
      await (monitorContext ? Promise.all([context.resume(), monitorContext.resume()]) : context.resume());
      if (generation !== this.generation) return;
      const inputAnalyser = context.createAnalyser();
      const outputAnalyser = context.createAnalyser();
      const inputGainNode = context.createGain();
      const outputGainNode = context.createGain();
      inputGainNode.gain.value = this.autoGainControl ? 1 : this.inputGain;
      outputGainNode.gain.value = this.outputGain;
      this.inputGainNode = inputGainNode;
      inputAnalyser.fftSize = this.inputSamples.length;
      outputAnalyser.fftSize = this.outputSamples.length;
      this.inputAnalyser = inputAnalyser;
      this.outputAnalyser = outputAnalyser;
      outputGainNode.connect(outputAnalyser);
      outputAnalyser.connect(context.destination);
      this.outputPlayback = { context, gainNode: outputGainNode, sources: new Set(), nextPlayback: 0, prerollNeeded: true };
      if (monitorContext) {
        const monitorGainNode = monitorContext.createGain();
        monitorGainNode.gain.value = this.outputGain;
        monitorGainNode.connect(monitorContext.destination);
        this.monitorPlayback = { context: monitorContext, gainNode: monitorGainNode, sources: new Set(), nextPlayback: 0, prerollNeeded: true };
      }
    } catch (error) {
      this.stop();
      throw error;
    }
  }

  async connectStream(outputRate: number, callbacks: ClientStreamCallbacks): Promise<void> {
    const context = this.context;
    const stream = this.stream;
    const inputGainNode = this.inputGainNode;
    const outputPlayback = this.outputPlayback;
    const monitorPlayback = this.monitorPlayback;
    const inputAnalyser = this.inputAnalyser;
    if (!context || !stream || !inputGainNode || !outputPlayback || !inputAnalyser) {
      throw new Error('Audio capture is not prepared.');
    }
    const generation = this.generation;
    const socket = new WebSocket(websocketUrl('/api/ws/audio'));
    socket.binaryType = 'arraybuffer';
    this.socket = socket;
    try {
      await new Promise<void>((resolve, reject) => {
        const cleanup = () => {
          clearTimeout(timeout);
          socket.onopen = null;
          socket.onerror = null;
          socket.onclose = null;
        };
        const timeout = setTimeout(() => {
          cleanup();
          socket.close();
          reject(new Error('Audio connection timed out.'));
        }, 10000);
        socket.onopen = () => { cleanup(); resolve(); };
        socket.onerror = () => { cleanup(); reject(new Error('Audio connection failed.')); };
        socket.onclose = event => {
          cleanup();
          reject(new Error(event.reason || `Audio connection closed (${event.code}).`));
        };
      });
      if (generation !== this.generation) return;
      socket.onclose = event => {
        socket.onerror = null;
        socket.onclose = null;
        if (generation !== this.generation) return;
        if (event.code === 4001) callbacks.onSuperseded?.();
        else if (event.code === 1000) callbacks.onClosed?.();
        else callbacks.onFailure(new Error('Audio connection disconnected.'));
      };
      socket.onerror = () => {
        socket.onerror = null;
        socket.onclose = null;
        if (generation === this.generation) callbacks.onFailure(new Error('Audio connection failed.'));
      };
      stream.getAudioTracks()[0]?.addEventListener('ended', () => {
        if (generation === this.generation) callbacks.onFailure(new Error('Microphone disconnected.'));
      });
      socket.onmessage = event => {
        const data = event.data;
        if (generation !== this.generation || !(data instanceof ArrayBuffer) || data.byteLength % 4) return;
        const samples = new Float32Array(data);
        if (!samples.length) return;
        const hasSignal = samples.some(sample => sample !== 0);
        const tailStart = Math.max(0, samples.length - Math.max(1, Math.round(outputRate * 0.01)));
        let tailHasSignal = false;
        for (let i = tailStart; i < samples.length; i++) {
          if (samples[i] !== 0) {
            tailHasSignal = true;
            break;
          }
        }
        this.schedulePlayback(outputPlayback, samples, outputRate, hasSignal, tailHasSignal);
        if (monitorPlayback) {
          this.schedulePlayback(monitorPlayback, samples, outputRate, hasSignal, tailHasSignal);
        }
      };
      const capture = new AudioWorkletNode(context, 'audio-capture');
      this.capture = capture;
      capture.port.onmessage = event => {
        if (generation !== this.generation) return;
        const chunk = event.data;
        if (!(chunk instanceof Float32Array) || !(chunk.buffer instanceof ArrayBuffer)) return;
        const { buffer } = chunk;
        if (socket.readyState === WebSocket.OPEN) {
          if (chunk.byteOffset === 0 && chunk.byteLength === buffer.byteLength) {
            socket.send(buffer);
          } else {
            socket.send(new Float32Array(buffer, chunk.byteOffset, chunk.length));
          }
        }
        if (buffer.byteLength > 0) {
          capture.port.postMessage(chunk, [buffer]);
        }
      };
      context.createMediaStreamSource(stream).connect(inputGainNode);
      inputGainNode.connect(inputAnalyser);
      inputAnalyser.connect(capture);
      capture.connect(context.destination);
    } catch (error) {
      this.stop();
      throw error;
    }
  }

  async start(inputRate: number, outputRate: number, callbacks: ClientStreamCallbacks) {
    await this.prepareCapture(inputRate);
    await this.connectStream(outputRate, callbacks);
  }

  stop() {
    ++this.generation;
    if (this.capture) {
      this.capture.port.onmessage = null;
      this.capture.port.close();
      this.capture.disconnect();
      this.capture = null;
    }
    this.inputGainNode?.disconnect();
    this.inputGainNode = null;
    this.stopPlayback(this.outputPlayback);
    this.outputPlayback = null;
    this.stopPlayback(this.monitorPlayback);
    this.monitorPlayback = null;
    this.inputAnalyser?.disconnect();
    this.outputAnalyser?.disconnect();
    this.inputAnalyser = null;
    this.outputAnalyser = null;
    this.stream?.getTracks().forEach(track => track.stop());
    this.stream = null;
    const socket = this.socket;
    this.socket = null;
    if (socket) {
      socket.onopen = null;
      socket.onmessage = null;
      socket.onerror = null;
      socket.onclose = null;
      socket.close();
    }
    if (this.context) void this.context.close();
    this.context = null;
    if (this.monitorContext) void this.monitorContext.close();
    this.monitorContext = null;
  }
}
