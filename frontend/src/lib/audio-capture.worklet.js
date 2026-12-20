const BUFFER_SAMPLES = 2048;
const BUFFER_BYTES = BUFFER_SAMPLES * Float32Array.BYTES_PER_ELEMENT;
const INITIAL_POOL_SIZE = 4;
const MAX_POOL_SIZE = 8;

class AudioCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buffer = new Float32Array(BUFFER_SAMPLES);
    this.pool = Array.from({ length: INITIAL_POOL_SIZE }, () => new Float32Array(BUFFER_SAMPLES));
    this.position = 0;
    this.port.onmessage = event => {
      const returned = event.data;
      if (this.pool.length >= MAX_POOL_SIZE) return;
      if (
        returned instanceof Float32Array
        && returned.length === BUFFER_SAMPLES
        && returned.byteOffset === 0
        && returned.buffer.byteLength === BUFFER_BYTES
      ) {
        this.pool.push(returned);
      } else if (returned instanceof ArrayBuffer && returned.byteLength === BUFFER_BYTES) {
        this.pool.push(new Float32Array(returned));
      }
    };
  }

  process(inputs) {
    const input = inputs[0]?.[0];
    if (!input) return true;
    let offset = 0;
    while (offset < input.length) {
      const remaining = BUFFER_SAMPLES - this.position;
      const count = Math.min(remaining, input.length - offset);
      if (count === input.length) {
        this.buffer.set(input, this.position);
      } else {
        for (let i = 0; i < count; i++) {
          this.buffer[this.position + i] = input[offset + i];
        }
      }
      this.position += count;
      offset += count;
      if (this.position === BUFFER_SAMPLES) {
        const chunk = this.buffer;
        this.buffer = this.pool.pop() ?? new Float32Array(BUFFER_SAMPLES);
        this.position = 0;
        this.port.postMessage(chunk, [chunk.buffer]);
      }
    }
    return true;
  }
}

registerProcessor('audio-capture', AudioCapture);
