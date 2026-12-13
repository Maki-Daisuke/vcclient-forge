import { test, expect, type Page } from './test-fixtures';
import { mockSession } from './session-fixtures';

async function openEditor(page: Page) {
  await page.goto('/');
  await page.getByRole('region', { name: 'モデル選択' }).getByRole('button', { name: '詳細設定', exact: true }).click();
  return page.getByRole('dialog', { name: 'モデルの詳細設定' });
}

test('saves a changed name with the latest model fields', async ({ page }) => {
  const state = await mockSession(page);
  const editor = await openEditor(page);
  await expect(editor.getByRole('button', { name: '保存' })).toBeDisabled();
  const modelB = state.models.find(model => model.id === 'model_b')!;
  modelB.future_setting = { keep: true };
  await editor.getByLabel('名前', { exact: true }).fill('新しい名前');
  await editor.getByRole('button', { name: '保存' }).click();
  await expect(editor).toHaveCount(0);
  expect(state.modelWrites).toHaveLength(1);
  expect(state.modelWrites[0].data).toEqual({ name: '新しい名前' });
  expect(state.models.find(model => model.id === 'model_b')).toMatchObject({ name: '新しい名前', future_setting: { keep: true }, id: 'model_b' });
  await expect(page.getByRole('heading', { name: '2. 新しい名前' })).toBeVisible();
});

test('cancels unsaved changes', async ({ page }) => {
  const state = await mockSession(page);
  const editor = await openEditor(page);
  await editor.getByLabel('名前', { exact: true }).fill('破棄する名前');
  await editor.getByRole('button', { name: 'キャンセル', exact: true }).click();
  await page.getByRole('region', { name: 'モデル選択' }).getByRole('button', { name: '詳細設定', exact: true }).click();
  await expect(editor.getByLabel('名前', { exact: true })).toHaveValue('Test model B');
  expect(state.modelWrites).toHaveLength(0);
});

test('previews the selected icon and clears the preview on cancel', async ({ page }) => {
  await mockSession(page);
  const editor = await openEditor(page);
  const image = editor.getByRole('img', { name: '新しいアイコン' });
  await expect(image).toHaveCount(0);
  const pixel = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+lmz8AAAAASUVORK5CYII=', 'base64');
  await editor.getByLabel('アイコンを選択').setInputFiles({ name: 'icon.png', mimeType: 'image/png', buffer: pixel });
  await expect(image).toBeVisible();
  await expect(image).toHaveAttribute('src', /^blob:/);
  await editor.getByRole('button', { name: 'キャンセル', exact: true }).click();
  await page.getByRole('region', { name: 'モデル選択' }).getByRole('button', { name: '詳細設定', exact: true }).click();
  await expect(image).toHaveCount(0);
});

test('uploads icon and updates name with icon_revision cache busting', async ({ page }) => {
  const state = await mockSession(page);
  const editor = await openEditor(page);
  await editor.getByLabel('名前', { exact: true }).fill('新しい名前');
  await editor.getByLabel('アイコンを選択').setInputFiles({ name: 'icon.png', mimeType: 'image/png', buffer: Buffer.from('image') });
  await editor.getByRole('button', { name: '保存' }).click();
  await expect(editor).toHaveCount(0);
  expect(state.modelWrites).toHaveLength(2);
  expect(state.modelWrites[0].data).toEqual({ name: '新しい名前' });
  expect(state.modelWrites[1].data.icon_file).toMatch(/^icon_2_icon\.png$/);
  await expect(page.locator('.portrait img')).toHaveAttribute('src', '/api/models/model_b/icon?v=2');
});

test('keeps the draft and leaves saved model unchanged when update fails', async ({ page }) => {
  const state = await mockSession(page);
  const modelB = state.models.find(model => model.id === 'model_b')!;
  const beforeRev = modelB.icon_revision;
  state.modelStatus = 500;
  const editor = await openEditor(page);
  await editor.getByLabel('名前', { exact: true }).fill('未保存の名前');
  await editor.getByLabel('アイコンを選択').setInputFiles({ name: 'icon.png', mimeType: 'image/png', buffer: Buffer.from('image') });
  await editor.getByRole('button', { name: '保存' }).click();
  await expect(editor.getByRole('alert')).toContainText('モデル情報を保存できませんでした');
  await expect(editor.getByLabel('名前', { exact: true })).toHaveValue('未保存の名前');
  expect(modelB.name).toBe('Test model B');
  expect(modelB.icon_revision).toBe(beforeRev);
});

test('allows editing model name and icon while conversion is running', async ({ page }) => {
  const state = await mockSession(page);
  state.active = true;
  const editor = await openEditor(page);
  await expect(editor.getByLabel('名前', { exact: true })).toBeEnabled();
  await expect(editor.getByLabel('アイコンを選択')).toBeEnabled();
  await expect(editor.getByRole('combobox', { name: '特徴抽出器', exact: true })).toBeDisabled();
  await expect(editor.getByText('特徴抽出器は音声の停止中に変更できます。')).toBeVisible();
  await expect(editor.getByRole('button', { name: 'モデルを削除' })).toHaveAttribute('aria-disabled', 'true');
  await editor.getByLabel('名前', { exact: true }).fill('変換中の新しい名前');
  await editor.getByLabel('アイコンを選択').setInputFiles({ name: 'icon.png', mimeType: 'image/png', buffer: Buffer.from('image') });
  await editor.getByRole('button', { name: '保存' }).click();
  await expect(editor).toHaveCount(0);
  expect(state.modelWrites).toHaveLength(2);
  expect(state.modelWrites[0].data).toEqual({ name: '変換中の新しい名前' });
  expect(state.modelWrites[1].data.icon_file).toMatch(/^icon_2_icon\.png$/);
  await expect(page.getByRole('heading', { name: '2. 変換中の新しい名前' })).toBeVisible();
  await expect(page.locator('.portrait img')).toHaveAttribute('src', '/api/models/model_b/icon?v=2');
  await expect(page.getByRole('button', { name: '停止', exact: true })).toBeVisible();
});

test('keeps the dialog open while saving', async ({ page }) => {
  const state = await mockSession(page);
  let release!: () => void;
  state.modelGate = new Promise<void>(resolve => { release = resolve; });
  const editor = await openEditor(page);
  await editor.getByLabel('名前', { exact: true }).fill('保存中の名前');
  await editor.getByRole('button', { name: '保存' }).click();
  await expect(editor.getByRole('status')).toHaveText('モデル情報を保存しています…');
  await expect(editor.getByRole('button', { name: 'キャンセル' })).toBeDisabled();
  await page.keyboard.press('Escape');
  await expect(editor).toBeVisible();
  release();
  await expect(editor).toHaveCount(0);
});

test('switches embedder from auto to an explicit override and back to auto', async ({ page }) => {
  const state = await mockSession(page);
  const editor = await openEditor(page);
  const select = editor.getByRole('combobox', { name: '特徴抽出器', exact: true });
  await expect(select).toHaveValue('auto');
  await expect(select.locator('option')).toHaveText([
    '自動',
    'ContentVec',
    'Japanese HuBERT (rinna)',
  ]);
  await select.selectOption('japanese-hubert-base');
  await editor.getByRole('button', { name: '保存' }).click();
  await expect(editor).toHaveCount(0);
  expect(state.modelWrites).toHaveLength(1);
  expect(state.modelWrites[0].data).toEqual({ embedder: 'japanese-hubert-base' });
  await expect(page.locator('.tags')).toContainText('Japanese HuBERT (rinna)');

  await page.getByRole('region', { name: 'モデル選択' }).getByRole('button', { name: '詳細設定', exact: true }).click();
  await expect(select).toHaveValue('japanese-hubert-base');
  await select.selectOption('auto');
  await editor.getByRole('button', { name: '保存' }).click();
  await expect(editor).toHaveCount(0);
  expect(state.modelWrites).toHaveLength(2);
  expect(state.modelWrites[1].data).toEqual({ embedder: 'auto' });
  await expect(page.locator('.tags')).toContainText('ContentVec');
});

test('shows declared metadata embedder for auto and preserves it across renames and overrides', async ({ page }) => {
  const state = await mockSession(page);
  const modelB = state.models.find(model => model.id === 'model_b')!;
  modelB.embedder = 'auto';
  modelB.metadata_embedder = 'spin-v2';

  const editor = await openEditor(page);
  await expect(page.locator('.tags')).toContainText('spin-v2');
  const select = editor.getByRole('combobox', { name: '特徴抽出器', exact: true });
  await expect(select).toHaveValue('auto');

  await editor.getByLabel('名前', { exact: true }).fill('Spinそのまま');
  await editor.getByRole('button', { name: '保存' }).click();
  await expect(editor).toHaveCount(0);
  expect(state.modelWrites[0].data).toEqual({ name: 'Spinそのまま' });
  expect(modelB.embedder).toBe('auto');
  expect(modelB.metadata_embedder).toBe('spin-v2');
  await expect(page.locator('.tags')).toContainText('spin-v2');

  await page.getByRole('region', { name: 'モデル選択' }).getByRole('button', { name: '詳細設定', exact: true }).click();
  await select.selectOption('japanese-hubert-base');
  await editor.getByRole('button', { name: '保存' }).click();
  await expect(editor).toHaveCount(0);
  await expect(page.locator('.tags')).toContainText('Japanese HuBERT (rinna)');

  await page.getByRole('region', { name: 'モデル選択' }).getByRole('button', { name: '詳細設定', exact: true }).click();
  await select.selectOption('auto');
  await editor.getByRole('button', { name: '保存' }).click();
  await expect(editor).toHaveCount(0);
  await expect(page.locator('.tags')).toContainText('spin-v2');
});

test('cancels unsaved embedder changes', async ({ page }) => {
  const state = await mockSession(page);
  const editor = await openEditor(page);
  const select = editor.getByRole('combobox', { name: '特徴抽出器', exact: true });
  await select.selectOption('japanese-hubert-base');
  await editor.getByRole('button', { name: 'キャンセル', exact: true }).click();
  await page.getByRole('region', { name: 'モデル選択' }).getByRole('button', { name: '詳細設定', exact: true }).click();
  await expect(editor.getByRole('combobox', { name: '特徴抽出器', exact: true })).toHaveValue('auto');
  expect(state.modelWrites).toHaveLength(0);
});
