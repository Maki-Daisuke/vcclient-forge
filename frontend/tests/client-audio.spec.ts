import { expect, test, type WebSocketRoute } from './test-fixtures';
import { openControlSections } from './catalog-fixtures';
import { mockSession } from './session-fixtures';

test('shows the audio mode when device settings are collapsed', async ({ page }) => {
  const state = await mockSession(page);
  await page.goto('/');
  const section = page.locator('details.input-section');
  const badge = section.locator('.control-group-summary-value');
  await expect(badge).toBeVisible();
  await expect(badge).toHaveText('サーバーモード');
  await section.locator('summary').click();
  await expect(badge).toBeHidden();
  await section.getByText('クライアントモード', { exact: true }).click();
  expect(state.config.input_mode).toBe('server');
  await section.locator('summary').click();
  await expect(badge).toBeVisible();
  await expect(badge).toHaveText('クライアントモード');
  await page.reload();
  await expect(badge).toHaveText('サーバーモード');
});

test('shows automatic gain in the volume section only in client mode', async ({ page }) => {
  const state = await mockSession(page);
  await page.addInitScript(() => {
    Object.defineProperty(navigator.mediaDevices, 'getSupportedConstraints', { value: () => ({ autoGainControl: true }) });
  });
  await page.goto('/');
  await openControlSections(page);
  const autoGain = page.getByRole('checkbox', { name: '自動音量調整' });
  await expect(autoGain).toHaveCount(0);
  await page.getByText('クライアントモード', { exact: true }).click();
  const volume = page.locator('details.control-group').filter({ has: page.locator('summary').getByText('音量コントロール') });
  await expect(volume.getByRole('checkbox', { name: '自動音量調整' })).toBeVisible();
  await expect(volume.getByRole('slider', { name: '入力音量' })).toBeEnabled();
  await volume.getByRole('slider', { name: '入力音量' }).press('ArrowRight');
  await expect(volume.getByRole('slider', { name: '入力音量' })).toHaveAttribute('aria-valuenow', '1.01');
  await autoGain.check();
  await expect(volume.getByRole('slider', { name: '入力音量' })).toBeDisabled();
  await autoGain.uncheck();
  await expect(volume.getByRole('slider', { name: '入力音量' })).toBeEnabled();
  await page.getByText('サーバーモード', { exact: true }).click();
  await expect(autoGain).toHaveCount(0);
  await expect(volume.getByRole('slider', { name: '入力音量' })).toBeEnabled();
  await page.getByText('クライアントモード', { exact: true }).click();
  await expect(volume.getByRole('slider', { name: '入力音量' })).toHaveAttribute('aria-valuenow', '1.01');
  expect(state.config.input_mode).toBe('server');
  await page.reload();
  await openControlSections(page);
  await page.getByText('クライアントモード', { exact: true }).click();
  await expect(volume.getByRole('slider', { name: '入力音量' })).toHaveAttribute('aria-valuenow', '1.01');
});

test('switches to client mode and reports a denied microphone without starting audio', async ({ page }) => {
  const state = await mockSession(page);
  state.outputSampleRate = 48000;
  await page.addInitScript(() => {
    Object.defineProperty(navigator.mediaDevices, 'getUserMedia', {
      value: () => Promise.reject(new DOMException('Permission denied', 'NotAllowedError')),
    });
  });
  await page.goto('/');
  await openControlSections(page);
  await page.getByText('クライアントモード', { exact: true }).click();
  expect(state.config.input_mode).toBe('server');
  await expect(page.getByRole('button', { name: 'デバイス再検出' })).toBeEnabled();
  await expect(page.getByRole('button', { name: 'デバイス再検出' }).locator('..')).toHaveCSS(
    'justify-content',
    /^(?:flex|flow)-end$/,
  );
  await page.getByRole('button', { name: '開始', exact: true }).click();
  await expect(page.getByRole('alert')).toContainText('マイクの許可');
  await expect(page.getByRole('button', { name: '開始', exact: true })).toBeVisible();
  expect(state.operations).not.toContain('start');
});

test('applies client gains before capture and playback and updates them while running', async ({ page }) => {
  const state = await mockSession(page);
  state.config.audio_input_device_sample_rate = 44_100;
  state.config.audio_output_device_sample_rate = 96_000;
  state.outputSampleRate = 48000;
  await page.routeWebSocket(/\/api\/ws\/audio$/, () => {});
  await page.addInitScript(() => {
    const original = AudioContext.prototype.createGain;
    AudioContext.prototype.createGain = function () {
      const node = original.call(this);
      const state = window as unknown as { gainNodes: GainNode[] };
      (state.gainNodes ??= []).push(node);
      return node;
    };
    const audio = new AudioContext();
    const destination = audio.createMediaStreamDestination();
    Object.defineProperty(navigator.mediaDevices, 'getUserMedia', { value: async () => destination.stream });
  });
  await page.goto('/');
  await openControlSections(page);
  await page.getByText('クライアントモード', { exact: true }).click();
  const input = page.getByRole('slider', { name: '入力音量' });
  const output = page.getByRole('slider', { name: '出力音量' });
  await input.press('ArrowRight');
  await output.press('ArrowLeft');
  await page.getByRole('button', { name: '開始', exact: true }).click();
  await expect(page.getByRole('button', { name: '停止', exact: true })).toBeVisible();
  await expect(page.getByRole('combobox', { name: '優先デバイス' })).toBeDisabled();
  for (const name of ['優先デバイス', 'チャンクフレーム（秒）', 'Extraフレーム（秒）']) {
    const group = page.getByRole('group', { name, exact: true });
    await group.hover();
    await expect(group.getByRole('tooltip')).toHaveText('音声の停止中に変更できます。');
    if (name !== '優先デバイス') await expect(page.getByRole('slider', { name })).toBeDisabled();
  }
  const gains = () => page.evaluate(() => (window as unknown as { gainNodes: GainNode[] }).gainNodes.map(node => node.gain.value));
  const contextRate = await page.evaluate(() =>
    (window as unknown as { gainNodes: GainNode[] }).gainNodes[0].context.sampleRate);
  expect(contextRate).toBe(48_000);
  expect(state.config.audio_input_device_sample_rate).toBe(44_100);
  expect(state.config.audio_output_device_sample_rate).toBe(96_000);
  expect((await gains())[0]).toBeCloseTo(1.01);
  expect((await gains())[1]).toBeCloseTo(0.99);
  await input.press('ArrowRight');
  await output.press('ArrowLeft');
  await expect.poll(async () => (await gains())[0]).toBeCloseTo(1.02);
  await expect.poll(async () => (await gains())[1]).toBeCloseTo(0.98);
});

test('streams microphone samples over WebSocket and releases the microphone on stop', async ({ page }) => {
  const state = await mockSession(page);
  state.outputSampleRate = 48000;
  state.config.input_mode = 'client';
  state.config.realtime_process_status_enabled = true;
  state.models.find(model => model.id === 'model_b')!.supports_f0 = true;
  let packets = 0;
  let statusSocket: WebSocketRoute | undefined;
  await page.routeWebSocket(/\/api\/ws\/audio$/, socket => {
    socket.onMessage(message => {
      if (message instanceof Buffer) {
        packets++;
        socket.send(Buffer.from(new Float32Array(2048).fill(0.25).buffer));
      }
    });
  });
  await page.routeWebSocket(/\/api\/ws\/status$/, socket => {
    statusSocket = socket;
  });
  await page.addInitScript(() => {
    const originalCreateGain = AudioContext.prototype.createGain;
    AudioContext.prototype.createGain = function () {
      const node = originalCreateGain.call(this);
      const state = window as unknown as { gainNodes: GainNode[] };
      (state.gainNodes ??= []).push(node);
      return node;
    };
    const originalStart = AudioBufferSourceNode.prototype.start;
    AudioBufferSourceNode.prototype.start = function (...args) {
      (window as unknown as { played: number }).played = ((window as unknown as { played: number }).played ?? 0) + 1;
      return originalStart.apply(this, args);
    };
    const audio = new AudioContext();
    document.addEventListener('click', () => { void audio.resume(); }, { once: true });
    const oscillator = audio.createOscillator();
    const destination = audio.createMediaStreamDestination();
    oscillator.connect(destination);
    oscillator.start();
    Object.defineProperty(navigator.mediaDevices, 'getSupportedConstraints', { value: () => ({ echoCancellation: true, noiseSuppression: true, autoGainControl: true }) });
    Object.defineProperty(navigator.mediaDevices, 'getUserMedia', { value: async (constraints: MediaStreamConstraints) => {
      (window as unknown as { capturedConstraints: MediaStreamConstraints }).capturedConstraints = constraints;
      return destination.stream;
    } });
    (window as unknown as { testStream: MediaStream }).testStream = destination.stream;
  });
  await page.goto('/');
  await openControlSections(page);
  const echo = page.getByRole('checkbox', { name: 'エコーキャンセル' });
  const noise = page.getByRole('checkbox', { name: 'ノイズサプレッション', exact: true });
  const autoGain = page.getByRole('checkbox', { name: '自動音量調整' });
  await expect(autoGain).not.toBeChecked();
  await expect(page.getByRole('checkbox', { name: 'ノイズサプレッション2を有効にする' })).toHaveCount(0);
  await echo.check();
  await noise.check();
  await autoGain.check();
  expect(JSON.parse(await page.evaluate(() => localStorage.getItem('vcclient-forge.browser-audio.v1')) ?? '{}'))
    .toEqual({ echoCancellation: true, noiseSuppression: true, autoGainControl: true });
  await expect(page.getByRole('radio', { name: 'FCPE' })).toBeEnabled();
  await page.getByRole('button', { name: '開始', exact: true }).click();
  await expect(page.getByRole('button', { name: '停止', exact: true })).toBeVisible();
  await expect(echo).toBeDisabled();
  await expect(noise).toBeDisabled();
  await expect(autoGain).toBeDisabled();
  for (const checkbox of [echo, noise, autoGain]) {
    const group = checkbox.locator('..').locator('..');
    const tooltip = group.getByRole('tooltip', { includeHidden: true });
    await expect(tooltip).toHaveText('音声の停止中に変更できます。');
    await group.hover();
    await expect(tooltip).toBeVisible();
    await group.focus();
    await expect(tooltip).toBeVisible();
  }
  expect(await page.evaluate(() => (window as unknown as { gainNodes: GainNode[] }).gainNodes.map(node => node.gain.value))).toEqual([1, 1]);
  await page.getByRole('slider', { name: '出力音量' }).press('ArrowRight');
  await expect.poll(() => page.evaluate(() => (window as unknown as { gainNodes: GainNode[] }).gainNodes[1].gain.value)).toBeCloseTo(1.01);
  expect(await page.evaluate(() => (window as unknown as { capturedConstraints: MediaStreamConstraints }).capturedConstraints.audio))
    .toMatchObject({ echoCancellation: { exact: true }, noiseSuppression: { exact: true }, autoGainControl: { exact: true } });
  await expect(page.getByRole('radio', { name: 'FCPE' })).toBeDisabled();
  await expect.poll(() => packets).toBeGreaterThan(0);
  await expect.poll(() => page.evaluate(() => (window as unknown as { played: number }).played ?? 0), { timeout: 10000 }).toBeGreaterThan(0);
  const bars = page.locator('.meter > span');
  await expect.poll(async () => Number.parseFloat(await bars.nth(0).evaluate(element => element.style.getPropertyValue('--empty')))).toBeLessThan(100);
  await expect.poll(async () => Number.parseFloat(await bars.nth(1).evaluate(element => element.style.getPropertyValue('--empty')))).toBeLessThan(100);
  await page.getByRole('navigation', { name: '詳細設定' }).getByRole('button', { name: '詳細設定', exact: true }).click();
  const realtime = page.getByRole('dialog').getByRole('checkbox', { name: 'リアルタイム表示' });
  await realtime.uncheck();
  await expect.poll(() => state.config.realtime_process_status_enabled).toBe(false);
  await expect(bars.nth(0)).toHaveAttribute('style', /--empty:\s*100%/);
  await expect(bars.nth(1)).toHaveAttribute('style', /--empty:\s*100%/);
  await expect(page.locator('.performance dl > div').nth(1)).toContainText('—');
  await realtime.check();
  await expect.poll(() => state.config.realtime_process_status_enabled).toBe(true);
  await page.keyboard.press('Escape');
  await expect.poll(async () => Number.parseFloat(await bars.nth(0).evaluate(element => element.style.getPropertyValue('--empty')))).toBeLessThan(100);
  await page.getByRole('slider', { name: 'ノイズゲートのしきい値' }).press('ArrowRight');
  await expect.poll(() => state.config.noise_gate).toBe(-54);
  await page.getByRole('slider', { name: 'ハイパスのカットオフ' }).press('ArrowRight');
  await expect.poll(() => state.config.high_pass_filter_cutoff).toBe(141);
  await page.getByRole('checkbox', { name: 'ローパスフィルタを有効にする' }).check();
  await expect.poll(() => state.config.enable_low_pass_filter).toBe(true);
  await page.getByRole('slider', { name: 'ローパスのカットオフ' }).press('ArrowLeft');
  await expect.poll(() => state.config.low_pass_filter_cutoff).toBe(9499);
  const passthrough = page.getByRole('button', { name: 'パススルー' });
  await passthrough.click();
  await page.getByRole('dialog', { name: 'パススルーを有効にしますか？' }).getByRole('button', { name: '有効化' }).click();
  await expect.poll(() => state.passThrough).toBe(true);
  await expect(passthrough).toHaveAttribute('aria-pressed', 'true');
  await expect.poll(() => Boolean(statusSocket)).toBe(true);
  statusSocket!.send(JSON.stringify({ type: 'realtime_process_status', data: { inputBufferSize: 4800, elapsedTime: 0.05 } }));
  const metrics = page.locator('.performance dl > div');
  await expect(metrics.nth(0)).toContainText('0.100 s');
  await expect(metrics.nth(1)).toContainText(/\d+\.\d{3} s/);
  await expect(page.locator('.buffer-chart .buffer-output')).toHaveCount(1);
  await expect(metrics.nth(2)).toContainText('0.050 s');
  await page.getByRole('button', { name: '停止', exact: true }).click();
  await expect(page.getByRole('button', { name: '開始', exact: true })).toBeVisible();
  await expect(page.getByRole('group', { name: '優先デバイス', exact: true })).toHaveCount(0);
  await expect(page.getByRole('radio', { name: 'FCPE' })).toBeEnabled();
  await expect(echo).toBeEnabled();
  await expect(noise).toBeEnabled();
  await expect(autoGain).toBeEnabled();
  for (const checkbox of [echo, noise, autoGain]) {
    await expect(checkbox.locator('..').locator('..').getByRole('tooltip', { includeHidden: true })).toHaveCount(0);
  }
  await expect(metrics.nth(0)).toContainText('—');
  await expect(metrics.nth(1)).toContainText('—');
  await expect(metrics.nth(2)).toContainText('—');
  await expect(bars.nth(0)).toHaveAttribute('style', /--empty:\s*100%/);
  await expect(bars.nth(1)).toHaveAttribute('style', /--empty:\s*100%/);
  expect(await page.evaluate(() => (window as unknown as { testStream: MediaStream }).testStream.getTracks()[0].readyState)).toBe('ended');
  await page.reload();
  await openControlSections(page);
  await expect(echo).toBeChecked();
  await expect(noise).toBeChecked();
  await expect(autoGain).toBeChecked();
});

test('disables processing options that the browser does not support', async ({ page }) => {
  const state = await mockSession(page);
  state.config.input_mode = 'client';
  await page.addInitScript(() => {
    Object.defineProperty(navigator.mediaDevices, 'getSupportedConstraints', { value: () => ({}) });
  });
  await page.goto('/');
  await openControlSections(page);
  await expect(page.getByRole('checkbox', { name: 'エコーキャンセル' })).toBeDisabled();
  await expect(page.getByRole('checkbox', { name: 'ノイズサプレッション', exact: true })).toBeDisabled();
  await expect(page.getByRole('checkbox', { name: '自動音量調整' })).toBeDisabled();
});

test('reports failure and releases the microphone if automatic gain control is not applied', async ({ page }) => {
  const state = await mockSession(page);
  state.config.input_mode = 'client';
  state.outputSampleRate = 48000;
  await page.addInitScript(() => {
    const audio = new AudioContext();
    const destination = audio.createMediaStreamDestination();
    Object.defineProperty(destination.stream.getAudioTracks()[0], 'getSettings', { value: () => ({ autoGainControl: false }) });
    Object.defineProperty(navigator.mediaDevices, 'getSupportedConstraints', { value: () => ({ autoGainControl: true }) });
    Object.defineProperty(navigator.mediaDevices, 'getUserMedia', { value: async () => destination.stream });
    (window as unknown as { testStream: MediaStream }).testStream = destination.stream;
  });
  await page.goto('/');
  await openControlSections(page);
  await page.getByRole('checkbox', { name: '自動音量調整' }).check();
  await page.getByRole('button', { name: '開始', exact: true }).click();
  await expect(page.getByRole('alert')).toContainText('The microphone could not enable the requested audio processing.');
  await expect(page.getByRole('button', { name: '開始', exact: true })).toBeVisible();
  expect(await page.evaluate(() => (window as unknown as { testStream: MediaStream }).testStream.getTracks()[0].readyState)).toBe('ended');
});

test('allows disabling a saved processing option if browser support is lost', async ({ page }) => {
  const state = await mockSession(page);
  state.config.input_mode = 'client';
  await page.addInitScript(() => {
    localStorage.setItem('vcclient-forge.browser-audio.v1', JSON.stringify({ autoGainControl: true }));
    Object.defineProperty(navigator.mediaDevices, 'getSupportedConstraints', { value: () => ({}) });
  });
  await page.goto('/');
  await openControlSections(page);
  const autoGain = page.getByRole('checkbox', { name: '自動音量調整' });
  await expect(autoGain).toBeChecked();
  await autoGain.uncheck();
  await expect(autoGain).toBeDisabled();
});

test('releases local capture without stopping the backend session when superseded (4001)', async ({ page }) => {
  const state = await mockSession(page);
  state.config.input_mode = 'client';
  state.outputSampleRate = 48000;
  let audioSocket: WebSocketRoute | undefined;
  await page.routeWebSocket(/\/api\/ws\/audio$/, socket => { audioSocket = socket; });
  await page.addInitScript(() => {
    const audio = new AudioContext();
    const destination = audio.createMediaStreamDestination();
    Object.defineProperty(navigator.mediaDevices, 'getUserMedia', { value: async () => destination.stream });
    (window as unknown as { testStream: MediaStream }).testStream = destination.stream;
  });
  await page.goto('/');
  await page.getByRole('button', { name: '開始', exact: true }).click();
  await expect(page.getByRole('button', { name: '停止', exact: true })).toBeVisible();
  await expect.poll(() => Boolean(audioSocket)).toBe(true);
  await audioSocket!.close({ code: 4001, reason: 'superseded' });
  await expect(page.getByRole('status').filter({ hasText: '別の接続がクライアント音声を引き継いだため' })).toBeVisible();
  expect(await page.evaluate(() => (window as unknown as { testStream: MediaStream }).testStream.getTracks()[0].readyState)).toBe('ended');
  expect(state.operations).toEqual(['start']);
  expect(state.active).toBe(true);
});

test('reconnects audio to the running client session after reload without stopping recording', async ({ page }) => {
  const state = await mockSession(page);
  state.config.input_mode = 'client';
  state.active = true;
  state.recording = true;
  let connections = 0;
  await page.routeWebSocket(/\/api\/ws\/audio$/, () => { connections++; });
  await page.addInitScript(() => {
    AudioContext.prototype.resume = async function () {};
    Object.defineProperty(navigator.mediaDevices, 'getUserMedia', { value: async () => {
      const audio = new AudioContext();
      return audio.createMediaStreamDestination().stream;
    } });
  });
  await page.goto('/');
  await expect.poll(() => connections).toBe(1);
  await page.reload();
  await expect.poll(() => connections).toBe(2);
  await expect(page.getByRole('button', { name: '停止', exact: true })).toBeEnabled();
  expect(state.active).toBe(true);
  expect(state.recording).toBe(true);
  expect(state.operations).toEqual([]);
  expect(state.sessionWrites).toEqual([]);
});

test('reports reconnect failure without stopping the running session', async ({ page }) => {
  const state = await mockSession(page);
  state.config.input_mode = 'client';
  state.active = true;
  await page.addInitScript(() => {
    Object.defineProperty(navigator.mediaDevices, 'getUserMedia', {
      value: () => Promise.reject(new DOMException('Permission denied', 'NotAllowedError')),
    });
  });
  await page.goto('/');
  await expect(page.getByRole('alert')).toContainText('マイクの許可');
  await expect(page.getByRole('button', { name: '停止', exact: true })).toBeEnabled();
  expect(state.active).toBe(true);
  expect(state.operations).toEqual([]);
  await page.getByRole('button', { name: '停止', exact: true }).click();
  await expect(page.getByRole('button', { name: '開始', exact: true })).toBeEnabled();
  expect(state.operations).toEqual(['stop']);
});

test('reconnects when a session finishes starting after the page loads', async ({ page }) => {
  const state = await mockSession(page);
  state.config.input_mode = 'client';
  state.starting = true;
  let connections = 0;
  await page.routeWebSocket(/\/api\/ws\/audio$/, () => { connections++; });
  await page.addInitScript(() => {
    AudioContext.prototype.resume = async function () {};
    Object.defineProperty(navigator.mediaDevices, 'getUserMedia', { value: async () => {
      const audio = new AudioContext();
      return audio.createMediaStreamDestination().stream;
    } });
  });
  await page.goto('/');
  await expect(page.getByRole('status').filter({ hasText: 'ウォームアップ中' })).toBeVisible();
  state.active = true;
  await expect.poll(() => connections).toBe(1);
  expect(state.operations).toEqual([]);
});

test('does not reconnect after stopping while microphone permission is pending', async ({ page }) => {
  const state = await mockSession(page);
  state.config.input_mode = 'client';
  state.active = true;
  let connections = 0;
  await page.routeWebSocket(/\/api\/ws\/audio$/, () => { connections++; });
  await page.addInitScript(() => {
    const audio = new AudioContext();
    const stream = audio.createMediaStreamDestination().stream;
    (window as unknown as { pendingStream: MediaStream }).pendingStream = stream;
    Object.defineProperty(navigator.mediaDevices, 'getUserMedia', { value: () => new Promise<MediaStream>(resolve => {
      (window as unknown as { allowMicrophone: () => void }).allowMicrophone = () => resolve(stream);
    }) });
  });
  await page.goto('/');
  await expect.poll(() => page.evaluate(() => typeof (window as unknown as { allowMicrophone?: () => void }).allowMicrophone)).toBe('function');
  await page.getByRole('button', { name: '停止', exact: true }).click();
  await page.evaluate(() => (window as unknown as { allowMicrophone: () => void }).allowMicrophone());
  await expect.poll(() => page.evaluate(() => (window as unknown as { pendingStream: MediaStream }).pendingStream.getTracks()[0].readyState)).toBe('ended');
  expect(connections).toBe(0);
  expect(state.operations).toEqual(['stop']);
});

test('selects client monitor device, prevents duplicate output/monitor picks, and cleans up missing devices on rescan', async ({ page }) => {
  await mockSession(page);
  await page.addInitScript(() => {
    const audio = new AudioContext();
    const destination = audio.createMediaStreamDestination();
    (window as unknown as { mockOutputs: Array<{ deviceId: string; label: string }> }).mockOutputs = [
      { deviceId: 'default', label: '既定 - スピーカー' },
      { deviceId: 'cable-1', label: 'CABLE Input' },
      { deviceId: 'monitor-1', label: 'Headphones' },
    ];
    Object.defineProperty(navigator.mediaDevices, 'getUserMedia', { value: async () => destination.stream });
    Object.defineProperty(navigator.mediaDevices, 'enumerateDevices', {
      value: async () => [
        { deviceId: 'mic-1', groupId: 'g1', kind: 'audioinput', label: 'Mic 1', toJSON() { return this; } },
        ...(window as unknown as { mockOutputs: Array<{ deviceId: string; label: string }> }).mockOutputs.map(output => ({
          deviceId: output.deviceId, groupId: 'g2', kind: 'audiooutput', label: output.label, toJSON() { return this; },
        })),
      ],
    });
  });
  await page.goto('/');
  await openControlSections(page);
  await page.getByText('クライアントモード', { exact: true }).click();
  await page.getByRole('button', { name: 'デバイス再検出' }).click();

  const output = page.getByRole('combobox', { name: '出力デバイス（スピーカー）', exact: true });
  const monitor = page.getByRole('combobox', { name: 'モニター用出力デバイス（スピーカー）', exact: true });
  await expect(output).toHaveValue('');
  await expect(monitor).toHaveValue('');
  await expect(monitor.locator('option[value=""]')).toHaveText('未選択');
  await expect(monitor.locator('option[value="default"]')).toBeDisabled();
  await expect(monitor.locator('option[value="cable-1"]')).toBeEnabled();
  await expect(monitor.locator('option[value="monitor-1"]')).toBeEnabled();

  await output.selectOption('cable-1');
  await expect(monitor.locator('option[value="cable-1"]')).toBeDisabled();
  await expect(monitor.locator('option[value="default"]')).toBeEnabled();
  await expect(monitor.locator('option[value="monitor-1"]')).toBeEnabled();

  await monitor.selectOption('monitor-1');
  await expect(output.locator('option[value="monitor-1"]')).toBeDisabled();
  await expect(output.locator('option[value=""]')).toBeEnabled();

  await monitor.selectOption('default');
  await expect(output.locator('option[value=""]')).toBeDisabled();
  await expect(output.locator('option[value="default"]')).toBeDisabled();

  await page.evaluate(() => {
    (window as unknown as { mockOutputs: Array<{ deviceId: string; label: string }> }).mockOutputs = [
      { deviceId: 'default', label: '既定 - スピーカー' },
      { deviceId: 'monitor-1', label: 'Headphones' },
    ];
  });
  await page.getByRole('button', { name: 'デバイス再検出' }).click();
  await expect(output).toHaveValue('');
  await expect(monitor).toHaveValue('');
});

test('disables output and monitor selectors when setSinkId is unsupported', async ({ page }) => {
  await mockSession(page);
  await page.addInitScript(() => {
    delete (AudioContext.prototype as unknown as { setSinkId?: unknown }).setSinkId;
  });
  await page.goto('/');
  await openControlSections(page);
  await page.getByText('クライアントモード', { exact: true }).click();

  await expect(page.getByRole('combobox', { name: '出力デバイス（スピーカー）', exact: true })).toBeDisabled();
  await expect(page.getByRole('combobox', { name: 'モニター用出力デバイス（スピーカー）', exact: true })).toBeDisabled();
  await expect(page.getByText('このブラウザでは既定の出力デバイスを使用します。出力・モニターデバイスの選択は利用できません。')).toBeVisible();
});

test('plays audio on both output and monitor devices with shared live output gain and closes both on stop', async ({ page }) => {
  const state = await mockSession(page);
  state.outputSampleRate = 48000;
  await page.routeWebSocket(/\/api\/ws\/audio$/, socket => {
    socket.onMessage(message => {
      if (message instanceof Buffer) {
        socket.send(Buffer.from(new Float32Array(2048).fill(0.25).buffer));
      }
    });
  });
  await page.addInitScript(() => {
    const helperAudio = new AudioContext();
    const destination = helperAudio.createMediaStreamDestination();
    const tracker = {
      contexts: [] as AudioContext[],
      sinks: [] as Array<{ contextIndex: number; sinkId: string; sampleRate: number }>,
      gains: [] as Array<{ contextIndex: number; node: GainNode }>,
      plays: [] as number[],
      closed: [] as number[],
    };
    (window as unknown as { audioTracker: typeof tracker }).audioTracker = tracker;
    const ensureContextIndex = (ctx: BaseAudioContext) => {
      const audioCtx = ctx as AudioContext;
      let idx = tracker.contexts.indexOf(audioCtx);
      if (idx === -1) {
        idx = tracker.contexts.length;
        tracker.contexts.push(audioCtx);
      }
      return idx;
    };

    const OriginalAudioContext = window.AudioContext;
    window.AudioContext = class extends OriginalAudioContext {
      constructor(options?: AudioContextOptions) {
        super(options);
        tracker.contexts.push(this);
      }
    };
    Object.defineProperty(AudioContext.prototype, 'setSinkId', {
      configurable: true,
      writable: true,
      value: async function (this: AudioContext, sinkId: string) {
        tracker.sinks.push({ contextIndex: ensureContextIndex(this), sinkId, sampleRate: this.sampleRate });
      },
    });
    const originalCreateGain = AudioContext.prototype.createGain;
    AudioContext.prototype.createGain = function () {
      const node = originalCreateGain.call(this);
      tracker.gains.push({ contextIndex: ensureContextIndex(this), node });
      return node;
    };
    const originalClose = AudioContext.prototype.close;
    AudioContext.prototype.close = function () {
      tracker.closed.push(ensureContextIndex(this));
      return originalClose.call(this);
    };
    const originalStart = AudioBufferSourceNode.prototype.start;
    AudioBufferSourceNode.prototype.start = function (...args) {
      tracker.plays.push(ensureContextIndex(this.context));
      return originalStart.apply(this, args);
    };

    Object.defineProperty(navigator.mediaDevices, 'getUserMedia', { value: async () => destination.stream });
    Object.defineProperty(navigator.mediaDevices, 'enumerateDevices', {
      value: async () => [
        { deviceId: 'mic-1', groupId: 'g1', kind: 'audioinput', label: 'Mic 1', toJSON() { return this; } },
        { deviceId: 'cable-1', groupId: 'g2', kind: 'audiooutput', label: 'CABLE Input', toJSON() { return this; } },
        { deviceId: 'monitor-1', groupId: 'g2', kind: 'audiooutput', label: 'Headphones', toJSON() { return this; } },
      ],
    });
  });

  await page.goto('/');
  await openControlSections(page);
  await page.getByText('クライアントモード', { exact: true }).click();
  await page.getByRole('button', { name: 'デバイス再検出' }).click();

  const output = page.getByRole('combobox', { name: '出力デバイス（スピーカー）', exact: true });
  const monitor = page.getByRole('combobox', { name: 'モニター用出力デバイス（スピーカー）', exact: true });
  await output.selectOption('cable-1');
  await monitor.selectOption('monitor-1');

  const outputVolume = page.getByRole('slider', { name: '出力音量' });
  await outputVolume.press('ArrowLeft');

  await page.getByRole('button', { name: '開始', exact: true }).click();
  await expect(page.getByRole('button', { name: '停止', exact: true })).toBeVisible();
  await expect(output).toBeDisabled();
  await expect(monitor).toBeDisabled();

  const sinks = await page.evaluate(() => (window as unknown as { audioTracker: { sinks: Array<{ contextIndex: number; sinkId: string; sampleRate: number }> } }).audioTracker.sinks);
  expect(sinks).toEqual([
    { contextIndex: 0, sinkId: 'cable-1', sampleRate: 48_000 },
    expect.objectContaining({ contextIndex: 1, sinkId: 'monitor-1' }),
  ]);

  const gainValues = () => page.evaluate(() =>
    (window as unknown as { audioTracker: { gains: Array<{ contextIndex: number; node: GainNode }> } }).audioTracker.gains
      .map(entry => ({ contextIndex: entry.contextIndex, value: entry.node.gain.value })));
  const initialGains = await gainValues();
  expect(initialGains).toHaveLength(3);
  expect(initialGains[0]).toEqual({ contextIndex: 0, value: 1 });
  expect(initialGains[1].contextIndex).toBe(0);
  expect(initialGains[1].value).toBeCloseTo(0.99);
  expect(initialGains[2].contextIndex).toBe(1);
  expect(initialGains[2].value).toBeCloseTo(0.99);

  await outputVolume.press('ArrowRight');
  await outputVolume.press('ArrowRight');
  await expect.poll(async () => (await gainValues())[1].value).toBeCloseTo(1.01);
  await expect.poll(async () => (await gainValues())[2].value).toBeCloseTo(1.01);

  await expect.poll(() => page.evaluate(() => {
    const plays = (window as unknown as { audioTracker: { plays: number[] } }).audioTracker.plays;
    return plays.includes(0) && plays.includes(1);
  }), { timeout: 10_000 }).toBe(true);

  await page.getByRole('button', { name: '停止', exact: true }).click();
  await expect(page.getByRole('button', { name: '開始', exact: true })).toBeVisible();
  await expect(output).toBeEnabled();
  await expect(monitor).toBeEnabled();
  const closed = await page.evaluate(() => (window as unknown as { audioTracker: { closed: number[] } }).audioTracker.closed);
  expect(closed).toContain(0);
  expect(closed).toContain(1);
});

test('closes both audio contexts without starting backend session if monitor setSinkId fails', async ({ page }) => {
  const state = await mockSession(page);
  state.outputSampleRate = 48000;
  await page.addInitScript(() => {
    const helperAudio = new AudioContext();
    const destination = helperAudio.createMediaStreamDestination();
    const tracker = { contexts: [] as AudioContext[], closed: [] as number[] };
    (window as unknown as { failureTracker: typeof tracker }).failureTracker = tracker;

    const OriginalAudioContext = window.AudioContext;
    window.AudioContext = class extends OriginalAudioContext {
      constructor(options?: AudioContextOptions) {
        super(options);
        tracker.contexts.push(this);
      }
    };
    Object.defineProperty(AudioContext.prototype, 'setSinkId', {
      configurable: true,
      writable: true,
      value: async function (sinkId: string) {
        if (sinkId === 'monitor-1') throw new DOMException('Device not found', 'NotFoundError');
      },
    });
    const originalClose = AudioContext.prototype.close;
    AudioContext.prototype.close = function () {
      const idx = tracker.contexts.indexOf(this);
      if (idx !== -1) tracker.closed.push(idx);
      return originalClose.call(this);
    };
    Object.defineProperty(navigator.mediaDevices, 'getUserMedia', { value: async () => destination.stream });
    Object.defineProperty(navigator.mediaDevices, 'enumerateDevices', {
      value: async () => [
        { deviceId: 'mic-1', groupId: 'g1', kind: 'audioinput', label: 'Mic 1', toJSON() { return this; } },
        { deviceId: 'monitor-1', groupId: 'g2', kind: 'audiooutput', label: 'Missing Headphones', toJSON() { return this; } },
      ],
    });
  });

  await page.goto('/');
  await openControlSections(page);
  await page.getByText('クライアントモード', { exact: true }).click();
  await page.getByRole('button', { name: 'デバイス再検出' }).click();
  await page.getByRole('combobox', { name: 'モニター用出力デバイス（スピーカー）', exact: true }).selectOption('monitor-1');
  await page.getByRole('button', { name: '開始', exact: true }).click();

  await expect(page.getByRole('alert')).toBeVisible();
  await expect(page.getByRole('button', { name: '開始', exact: true })).toBeVisible();
  expect(state.operations).not.toContain('start');
  const closed = await page.evaluate(() => (window as unknown as { failureTracker: { closed: number[] } }).failureTracker.closed);
  expect(closed).toContain(0);
  expect(closed).toContain(1);
});

test('recycles transferred AudioWorklet capture buffers across frames without dropping samples', async ({ page }) => {
  const state = await mockSession(page);
  state.config.input_mode = 'client';
  state.outputSampleRate = 48000;
  const frameSamples: number[] = [];
  let packetSizesValid = true;
  await page.routeWebSocket(/\/api\/ws\/audio$/, socket => {
    socket.onMessage(message => {
      if (!(message instanceof Buffer)) return;
      if (message.byteLength !== 2048 * Float32Array.BYTES_PER_ELEMENT) {
        packetSizesValid = false;
        return;
      }
      const floats = new Float32Array(message.buffer, message.byteOffset, 2048);
      frameSamples.push(floats[0]);
    });
  });
  await page.addInitScript(() => {
    const stats = { recycledCount: 0, detachedAfterRecycle: true };
    (window as unknown as { recycleStats: typeof stats }).recycleStats = stats;

    const OriginalWorkletNode = window.AudioWorkletNode;
    window.AudioWorkletNode = class extends OriginalWorkletNode {
      constructor(context: BaseAudioContext, name: string, options?: AudioWorkletNodeOptions) {
        super(context, name, options);
        const originalPostMessage = this.port.postMessage.bind(this.port);
        this.port.postMessage = ((message: unknown, transferOrOptions?: Transferable[] | StructuredSerializeOptions) => {
          const trackedBuffer = message instanceof Float32Array
            ? message.buffer
            : message instanceof ArrayBuffer
              ? message
              : null;
          if (Array.isArray(transferOrOptions)) {
            originalPostMessage(message, transferOrOptions);
          } else {
            originalPostMessage(message, transferOrOptions);
          }
          stats.recycledCount++;
          if (!trackedBuffer || trackedBuffer.byteLength !== 0) {
            stats.detachedAfterRecycle = false;
          }
        }) as typeof this.port.postMessage;
      }
    };

    const helperAudio = new AudioContext({ sampleRate: 48000 });
    document.addEventListener('click', () => { void helperAudio.resume(); }, { once: true });
    const constantSource = helperAudio.createConstantSource();
    constantSource.offset.value = 0.375;
    const destination = helperAudio.createMediaStreamDestination();
    constantSource.connect(destination);
    constantSource.start();
    Object.defineProperty(navigator.mediaDevices, 'getUserMedia', { value: async () => destination.stream });
  });

  await page.goto('/');
  await page.getByRole('button', { name: '開始', exact: true }).click();
  await expect(page.getByRole('button', { name: '停止', exact: true })).toBeVisible();

  // Wait past INITIAL_POOL_SIZE (4) and MAX_POOL_SIZE (8) frames to exercise full buffer recycling
  await expect.poll(() => frameSamples.length, { timeout: 10_000 }).toBeGreaterThanOrEqual(12);
  expect(packetSizesValid).toBe(true);
  const nonSilentFrames = frameSamples.filter(v => Math.abs(v - 0.375) < 0.05);
  expect(nonSilentFrames.length).toBeGreaterThanOrEqual(8);

  const recycleStats = await page.evaluate(
    () => (window as unknown as { recycleStats: { recycledCount: number; detachedAfterRecycle: boolean } }).recycleStats,
  );
  expect(recycleStats.recycledCount).toBeGreaterThanOrEqual(12);
  expect(recycleStats.detachedAfterRecycle).toBe(true);

  await page.getByRole('button', { name: '停止', exact: true }).click();
  await expect(page.getByRole('button', { name: '開始', exact: true })).toBeVisible();
});
