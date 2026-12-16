import { ApiError } from './api-error';
import { readSessionState, sendMultipart } from './api';

export interface ModelUploadOptions {
  name?: string;
  icon?: File | null;
}

export async function importModel(
  model: File,
  index: File | null,
  signal: AbortSignal,
  progress: (bytes: number) => void,
  registering: () => void,
  { name, icon }: ModelUploadOptions = {},
): Promise<string> {
  const ext = /\.(onnx|pth)$/i.exec(model.name)?.[0].toLowerCase();
  if (!ext || model.size === 0 || (index && (!/\.index$/i.test(index.name) || index.size === 0))) {
    throw new ApiError('invalid_response');
  }
  const { session } = await readSessionState(signal);
  if (session.status === 'starting') throw new ApiError('starting');
  const form = new FormData();
  form.append('name', name ?? (model.name.slice(0, -ext.length).trim() || model.name));
  form.append('model_file', model, model.name);
  if (index) form.append('index_file', index, index.name);
  if (icon) form.append('icon_file', icon, icon.name);
  const response = await sendMultipart({
    method: 'POST',
    url: '/api/models',
    body: form,
    signal,
    onProgress: loaded => progress(loaded),
    onUploaded: registering,
  });
  if (!response || typeof response !== 'object' || !('id' in response) || typeof response.id !== 'string' || !response.id) {
    throw new ApiError('invalid_response');
  }
  return response.id;
}
