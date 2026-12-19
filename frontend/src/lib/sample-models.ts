import catalog from './sample-models.json' with { type: 'json' };

export type SampleModelType = 'onnx' | 'pth';

interface SampleFile {
  downloadUrl: readonly string[];
}

interface VerifiedSampleFile extends SampleFile {
  sha256: string;
  sizeBytes?: number;
}

export interface SampleModel extends VerifiedSampleFile {
  id: string;
  name: string;
  type: SampleModelType;
  description?: { en: string; ja: string };
  sourceUrl: string;
  termsUrl: string;
  license: string;
  credit: string;
  creditUrl?: string;
  icon?: SampleFile;
  index?: VerifiedSampleFile;
}

function parseSampleModelType(value: string): SampleModelType {
  if (value === 'onnx' || value === 'pth') return value;
  throw new Error(`Unsupported sample model type: ${value}`);
}

export const sampleModels: readonly SampleModel[] = catalog.map(entry => ({
  ...entry,
  type: parseSampleModelType(entry.type),
}));

const IMAGE_MIME_TO_EXT: Record<string, string> = {
  'image/png': '.png',
  'image/jpeg': '.jpg',
  'image/jpg': '.jpg',
  'image/webp': '.webp',
  'image/gif': '.gif',
  'image/avif': '.avif',
  'image/bmp': '.bmp',
};

export class SampleIntegrityError extends Error {
  constructor(public filename: string) {
    super(filename);
  }
}

export async function downloadVerifiedSampleFile(
  file: VerifiedSampleFile,
  filename: string,
  signal: AbortSignal,
  onProgress: (bytes: number) => void,
): Promise<File> {
  if (!/^[a-f0-9]{64}$/.test(file.sha256)) throw new SampleIntegrityError(filename);
  const urls = file.downloadUrl.filter(Boolean);
  if (urls.length === 0) throw new Error('Sample download failed');
  let lastError: unknown;
  for (let i = 0; i < urls.length; i++) {
    signal.throwIfAborted();
    if (i > 0) onProgress(0);
    try {
      const response = await fetch(urls[i]!, { credentials: 'omit', signal });
      if (!response.ok || !response.body) {
        void response.body?.cancel().catch(() => {});
        throw new Error('Sample download failed');
      }
      let received = 0;
      const progress = new TransformStream<Uint8Array, Uint8Array>({
        transform(chunk, controller) {
          received += chunk.byteLength;
          if (file.sizeBytes != null && received > file.sizeBytes) throw new SampleIntegrityError(filename);
          onProgress(received);
          controller.enqueue(chunk);
        },
      });
      const bytes = await new Response(response.body.pipeThrough(progress)).arrayBuffer();
      if (bytes.byteLength === 0 || (file.sizeBytes != null && bytes.byteLength !== file.sizeBytes)) {
        throw new SampleIntegrityError(filename);
      }
      const digest = await crypto.subtle.digest('SHA-256', bytes);
      signal.throwIfAborted();
      const sha256 = Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, '0')).join('');
      if (sha256 !== file.sha256) throw new SampleIntegrityError(filename);
      return new File([bytes], filename, { type: 'application/octet-stream' });
    } catch (error) {
      signal.throwIfAborted();
      lastError = error;
    }
  }
  throw lastError;
}

export async function downloadSampleIcon(icon: SampleFile, signal: AbortSignal): Promise<File | null> {
  for (const url of icon.downloadUrl) {
    signal.throwIfAborted();
    if (!url) continue;
    try {
      const response = await fetch(url, { credentials: 'omit', signal });
      if (!response.ok) {
        void response.body?.cancel().catch(() => {});
        continue;
      }
      const blob = await response.blob();
      const mime = blob.type.split(';', 1)[0]!.trim().toLowerCase();
      const ext = Object.hasOwn(IMAGE_MIME_TO_EXT, mime) ? IMAGE_MIME_TO_EXT[mime] : undefined;
      if (!blob.size || !ext) continue;
      return new File([blob], `icon${ext}`, { type: mime });
    } catch {
      signal.throwIfAborted();
    }
  }
  return null;
}

export function sampleDownloadSize(sample: SampleModel): number | undefined {
  if (sample.sizeBytes == null || (sample.index && sample.index.sizeBytes == null)) return undefined;
  return sample.sizeBytes + (sample.index?.sizeBytes ?? 0);
}

export async function downloadSampleFiles(
  sample: SampleModel,
  signal: AbortSignal,
  onProgress: (bytes: number) => void,
): Promise<{ model: File; index: File | null; icon: File | null }> {
  const model = await downloadVerifiedSampleFile(sample, `model.${sample.type}`, signal, onProgress);
  const index = sample.index
    ? await downloadVerifiedSampleFile(sample.index, 'model.index', signal, bytes => onProgress(model.size + bytes))
    : null;
  const icon = sample.icon ? await downloadSampleIcon(sample.icon, signal) : null;
  signal.throwIfAborted();
  return { model, index, icon };
}
