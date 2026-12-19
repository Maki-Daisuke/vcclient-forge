import catalog from './sample-models.json' with { type: 'json' };

interface SampleFile {
  filename: string;
  downloadUrl: readonly string[];
}

interface VerifiedSampleFile extends SampleFile {
  sha256: string;
  sizeBytes?: number;
}

export interface SampleModel extends VerifiedSampleFile {
  id: string;
  name: string;
  description?: { en: string; ja: string };
  sourceUrl: string;
  termsUrl: string;
  license: string;
  credit: string;
  creditUrl?: string;
  icon?: SampleFile;
  index?: VerifiedSampleFile;
}

export const sampleModels: readonly SampleModel[] = catalog;

export class SampleIntegrityError extends Error {
  constructor(public filename: string) {
    super(filename);
  }
}

export async function downloadVerifiedSampleFile(
  file: VerifiedSampleFile,
  signal: AbortSignal,
  onProgress: (bytes: number) => void,
): Promise<File> {
  if (!/^[a-f0-9]{64}$/.test(file.sha256)) throw new SampleIntegrityError(file.filename);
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
          if (file.sizeBytes != null && received > file.sizeBytes) throw new SampleIntegrityError(file.filename);
          onProgress(received);
          controller.enqueue(chunk);
        },
      });
      const bytes = await new Response(response.body.pipeThrough(progress)).arrayBuffer();
      if (bytes.byteLength === 0 || (file.sizeBytes != null && bytes.byteLength !== file.sizeBytes)) {
        throw new SampleIntegrityError(file.filename);
      }
      const digest = await crypto.subtle.digest('SHA-256', bytes);
      signal.throwIfAborted();
      const sha256 = Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, '0')).join('');
      if (sha256 !== file.sha256) throw new SampleIntegrityError(file.filename);
      return new File([bytes], file.filename, { type: 'application/octet-stream' });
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
      if (!blob.size || !/^image\//i.test(blob.type)) continue;
      return new File([blob], icon.filename, { type: blob.type });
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
  const model = await downloadVerifiedSampleFile(sample, signal, onProgress);
  const index = sample.index
    ? await downloadVerifiedSampleFile(sample.index, signal, bytes => onProgress(model.size + bytes))
    : null;
  const icon = sample.icon ? await downloadSampleIcon(sample.icon, signal) : null;
  signal.throwIfAborted();
  return { model, index, icon };
}
