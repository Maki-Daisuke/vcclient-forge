import { expect, test } from './test-fixtures';
import { openControlSections } from './catalog-fixtures';
import { mockSession } from './session-fixtures';

test('uses the same label and alignment for all three sample rate selectors', async ({ page }) => {
  await mockSession(page);
  await page.goto('/');
  await openControlSections(page);
  await page.getByRole('switch', { name: '詳細設定', exact: true }).check();

  const rates = page.getByRole('combobox', { name: /デバイスのサンプルレート \(Hz\)$/ });
  await expect(rates).toHaveCount(3);
  await expect(page.getByText('サンプルレート (Hz)', { exact: true })).toHaveCount(3);
  for (const width of [1280, 400]) {
    await page.setViewportSize({ width, height: 800 });
    const [input, output, monitor] = await rates.evaluateAll(selects =>
      selects.map(select => select.getBoundingClientRect()));
    for (const rate of [output, monitor]) {
      expect(rate.width).toBeCloseTo(input.width);
      expect(rate.left).toBeCloseTo(input.left);
    }
  }
  await page.getByRole('combobox', { name: '表示言語', exact: true }).selectOption('en');
  await expect(page.getByText('Sample rate (Hz)', { exact: true })).toHaveCount(3);
});

test('keeps input format choices stable during session polling', async ({ page }) => {
  await page.clock.install();
  await mockSession(page);
  const formatRequests: string[] = [];
  page.on('request', request => {
    const url = new URL(request.url());
    if (url.pathname.endsWith('/formats')) formatRequests.push(url.href);
  });
  await page.goto('/');
  await openControlSections(page);

  const rate = page.getByRole('combobox', { name: '入力デバイスのサンプルレート (Hz)' });
  const channel = page.getByRole('combobox', { name: 'チャンネル', exact: true });
  await expect(rate.getByRole('option')).toHaveText(['自動', '44100', '48000', '96000']);
  await rate.focus();
  const waitForSessionPoll = () => page.waitForResponse(response =>
    new URL(response.url()).pathname === '/api/session' && response.request().method() === 'GET');
  for (let pollCount = 0; pollCount < 2; pollCount++) {
    const polled = waitForSessionPoll();
    await page.clock.fastForward(2_100);
    await polled;
  }

  expect(formatRequests).toHaveLength(1);
  await expect(rate).toBeFocused();
  await expect(channel.getByRole('option')).toHaveText(['1', '2']);
  await rate.selectOption('96000');
  await channel.selectOption('2');
  expect(formatRequests).toHaveLength(1);
});

test('preserves per-device WASAPI settings when updating a running session', async ({ page }) => {
  const state = await mockSession(page);
  state.config.audio_input_wasapi_exclusive = true;
  state.config.audio_output_wasapi_exclusive = false;
  state.config.audio_monitor_wasapi_exclusive = true;
  state.active = true;
  await page.goto('/');
  await openControlSections(page);

  await page.getByRole('slider', { name: '入力音量', exact: true }).press('ArrowRight');
  await expect.poll(() => state.writes.length).toBe(1);
  expect(state.sessionWrites[0]).not.toHaveProperty('wasapi_exclusive_enabled');
  expect(state.sessionWrites[0]).toMatchObject({
    audio_input_wasapi_exclusive: true,
    audio_output_wasapi_exclusive: false,
    audio_monitor_wasapi_exclusive: true,
  });
});

test('disables both WASAPI modes of a device selected for the other output', async ({ page }) => {
  await mockSession(page);
  await page.goto('/');
  await openControlSections(page);

  const output = page.getByRole('combobox', { name: '出力デバイス（スピーカー）', exact: true });
  const monitor = page.getByRole('combobox', { name: 'モニター用出力デバイス（スピーカー）', exact: true });
  await expect(monitor.locator('option[value="11"]')).toBeDisabled();
  await expect(monitor.locator('option[value="11:exclusive"]')).toBeDisabled();

  await monitor.selectOption('25:exclusive');
  await expect(output.locator('option[value="25"]')).toBeDisabled();
  await expect(output.locator('option[value="25:exclusive"]')).toBeDisabled();

  await monitor.selectOption('-1');
  await expect(output.locator('option[value="25"]')).toBeEnabled();
  await expect(output.locator('option[value="25:exclusive"]')).toBeEnabled();
});

test('keeps advanced settings open when changing a saved exclusive input to shared', async ({ page }) => {
  const state = await mockSession(page);
  state.config.audio_input_device_sample_rate = -1;
  state.config.audio_output_device_sample_rate = -1;
  state.config.audio_input_wasapi_exclusive = true;
  await page.goto('/');
  await openControlSections(page);

  const advanced = page.getByRole('switch', { name: '詳細設定', exact: true });
  const input = page.getByRole('combobox', { name: '入力デバイス（マイク）', exact: true });
  const rate = page.getByRole('combobox', { name: '入力デバイスのサンプルレート (Hz)' });
  await expect(advanced).toBeChecked();
  await expect(input).toHaveValue('8:exclusive');
  await input.selectOption('8');
  await expect(advanced).toBeChecked();
  await expect(rate).toBeEnabled();
  await expect(rate).toHaveValue('-1');
});

test('hides advanced audio controls and resets their settings when switched off', async ({ page }) => {
  const state = await mockSession(page);
  state.config.audio_input_device_sample_rate = -1;
  state.config.audio_output_device_sample_rate = -1;
  await page.goto('/');
  await openControlSections(page);

  const advanced = page.getByRole('switch', { name: '詳細設定', exact: true });
  const legacy = page.getByRole('checkbox', { name: 'レガシーデバイスを表示' });
  const channel = page.getByRole('combobox', { name: 'チャンネル', exact: true });
  const inputRate = page.getByRole('combobox', { name: '入力デバイスのサンプルレート (Hz)' });
  const rates = page.getByRole('combobox', { name: /^(出力|モニター)デバイスのサンプルレート/ });
  const input = page.getByRole('combobox', { name: '入力デバイス（マイク）', exact: true });
  const output = page.getByRole('combobox', { name: '出力デバイス（スピーカー）', exact: true });
  const monitor = page.getByRole('combobox', { name: 'モニター用出力デバイス（スピーカー）', exact: true });

  await expect(advanced).not.toBeChecked();
  await expect(input.locator('option[value$=":exclusive"]')).toHaveCount(0);
  await expect(legacy).toHaveCount(0);
  await expect(channel).toHaveCount(0);
  await expect(inputRate).toHaveCount(0);
  await expect(rates).toHaveCount(0);

  await advanced.check();
  await legacy.check();
  await input.selectOption('8:exclusive');
  await inputRate.selectOption('96000');
  await channel.selectOption('2');
  await monitor.selectOption('25:exclusive');
  await expect(rates).toHaveCount(2);
  for (const rate of await rates.all()) await rate.selectOption('96000');

  await advanced.uncheck();
  await expect(input).toHaveValue('-1');
  await expect(output).toHaveValue('11');
  await expect(monitor).toHaveValue('-1');
  await expect(input.locator('option[value$=":exclusive"]')).toHaveCount(0);
  await expect(rates).toHaveCount(0);
  await expect(inputRate).toHaveCount(0);
  await expect(legacy).toHaveCount(0);

  await advanced.check();
  await expect(legacy).not.toBeChecked();
  await expect(channel).toBeDisabled();
  await input.selectOption('8');
  await expect(channel).toHaveValue('1');
  await expect(inputRate).toHaveValue('-1');
  for (const rate of await rates.all()) await expect(rate).toHaveValue('-1');
  await advanced.uncheck();
  await input.selectOption('8');
  await page.getByRole('button', { name: '開始', exact: true }).click();
  await expect(page.getByRole('button', { name: '停止', exact: true })).toBeVisible();
  expect(state.sessionWrites[0]).toMatchObject({
    audio_input_device_channel: 1,
    audio_input_wasapi_exclusive: false,
    audio_monitor_wasapi_exclusive: false,
    audio_monitor_device_index: -1,
    audio_input_device_sample_rate: -1,
    audio_output_device_sample_rate: -1,
    audio_monitor_device_sample_rate: -1,
  });
  await expect(advanced).toBeDisabled();
});

test('applies WASAPI mode per stream and preserves the rate when switching modes', async ({ page }) => {
  const state = await mockSession(page);
  await page.goto('/');
  await openControlSections(page);
  await expect(page.getByRole('switch', { name: '詳細設定', exact: true })).toBeChecked();

  const input = page.getByRole('combobox', { name: '入力デバイス（マイク）', exact: true });
  const output = page.getByRole('combobox', { name: '出力デバイス（スピーカー）', exact: true });
  const channel = page.getByRole('combobox', { name: 'チャンネル', exact: true });
  await expect(channel).toHaveValue('1');
  await expect(channel.getByRole('option')).toHaveText(['1', '2']);
  await input.selectOption({ label: 'USB microphone (WASAPI・排他)' });
  await expect(output.locator('option:checked')).toHaveText('USB speakers (WASAPI・共有)');
  const inputRate = page.getByRole('combobox', { name: '入力デバイスのサンプルレート (Hz)' });
  await expect(inputRate.getByRole('option')).toHaveText(['自動', '44100', '48000', '96000']);
  const outputRate = page.getByRole('combobox', { name: '出力デバイスのサンプルレート (Hz)' });
  const monitorRate = page.getByRole('combobox', { name: 'モニターデバイスのサンプルレート (Hz)' });
  await expect(monitorRate).toBeDisabled();
  await inputRate.selectOption('48000');
  await expect(channel.getByRole('option')).toHaveText(['1']);
  await inputRate.selectOption('96000');
  await channel.selectOption('2');
  await inputRate.selectOption('-1');
  await expect(channel).toHaveValue('1');
  await expect(channel.getByRole('option')).toHaveText(['1']);
  await inputRate.selectOption('96000');
  await channel.selectOption('2');
  await expect(outputRate.getByRole('option')).toHaveText(['自動', '48000', '96000']);
  await outputRate.selectOption('-1');
  const monitor = page.getByRole('combobox', { name: 'モニター用出力デバイス（スピーカー）', exact: true });
  await monitor.selectOption('25:exclusive');
  await expect(monitorRate.getByRole('option')).toHaveText(['自動', '96000']);
  await monitorRate.selectOption('96000');
  expect(state.writes).toHaveLength(0);

  await page.getByRole('button', { name: '開始', exact: true }).click();
  await expect(page.getByRole('button', { name: '停止', exact: true })).toBeVisible();
  const expected = {
    audio_input_device_channel: 2,
    audio_input_wasapi_exclusive: true,
    audio_output_wasapi_exclusive: false,
    audio_monitor_wasapi_exclusive: true,
    audio_input_device_sample_rate: 96000,
    audio_output_device_sample_rate: -1,
    audio_monitor_device_sample_rate: 96000,
  };
  expect(state.config).toMatchObject(expected);
  expect(state.sessionWrites[0]).toMatchObject(expected);
  await expect(input).toBeDisabled();
  await expect(inputRate).toBeDisabled();

  await page.getByRole('button', { name: '停止', exact: true }).click();
  await input.selectOption({ label: 'USB microphone (WASAPI・共有)' });
  await expect(inputRate).toHaveValue('96000');
  await page.getByRole('button', { name: '開始', exact: true }).click();
  await expect(page.getByRole('button', { name: '停止', exact: true })).toBeVisible();
  expect(state.config.audio_input_wasapi_exclusive).toBe(false);
  expect(state.sessionWrites[1]).toMatchObject({
    audio_input_wasapi_exclusive: false,
    audio_input_device_sample_rate: 96000,
  });
});
