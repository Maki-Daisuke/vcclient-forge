<script lang="ts">
  import { useCatalog } from '../lib/catalog.svelte';
  import { useUi } from '../lib/ui.svelte';
  import PendingIndicator from './PendingIndicator.svelte';
  let { label, id, direction, exclusive, showExclusive, unavailableId, disabled = true, wasapiOnly = false, needsSelection = false, pending = false, onchange }: {
    label: string;
    id: number | null | undefined;
    direction: 'input' | 'output';
    exclusive: boolean;
    showExclusive: boolean;
    unavailableId?: number | null;
    disabled?: boolean;
    wasapiOnly?: boolean;
    needsSelection?: boolean;
    pending?: boolean;
    onchange?: (id: number, exclusive: boolean) => void;
  } = $props();
  const catalog = useCatalog();
  const ui = useUi();
  const devices = $derived(catalog.deviceState.status === 'ready' ? catalog.deviceState.devices[direction] : []);
  const visibleDevices = $derived(wasapiOnly ? devices.filter(device => /wasapi/i.test(device.host)) : devices);
  const selectedDevice = $derived(devices.find(device => device.id === id));
  const selectedExclusive = $derived(exclusive && !!selectedDevice && /wasapi/i.test(selectedDevice.host));
  const value = $derived.by(() => {
    if (id === null || id === undefined) return '—';
    if (id < 0) return ui.t('common.settings_dialog.unselected');
    const state = catalog.deviceState;
    if (state.status === 'ready') {
      const device = state.devices[direction].find(device => device.id === id);
      if (device && /wasapi/i.test(device.host)) {
        return `${device.name} (${ui.t(selectedExclusive ? 'forge.wasapi_exclusive' : 'forge.wasapi_shared')})`;
      }
      if (device) return device.host ? `${device.name} (${device.host})` : device.name;
    }
    const status = state.status === 'ready' ? 'missing' : state.status;
    return ui.t(`forge.device_${status}`, { id });
  });
</script>

<label class="select-field">
  <span>{label} {#if pending}<PendingIndicator />{/if}</span>
  <select value={id == null || needsSelection ? '' : selectedExclusive ? `${id}:exclusive` : String(id)}
    title={needsSelection ? ui.t('forge.device_reselect') : value}
    disabled={disabled || catalog.deviceState.status !== 'ready'}
    onchange={event => {
      const [deviceId, mode] = event.currentTarget.value.split(':');
      onchange?.(Number(deviceId), mode === 'exclusive');
    }}>
    {#if id == null || needsSelection}<option value="" disabled hidden>{needsSelection ? ui.t('common.settings_dialog.unselected') : '—'}</option>{/if}
    <option value="-1">{ui.t('common.settings_dialog.unselected')}</option>
    {#if id != null && id !== -1 && !visibleDevices.some(device => device.id === id)}
      <option value={String(id)} disabled>{value}</option>
    {/if}
    {#each visibleDevices as device (device.id)}
      {@const unavailable = device.id === unavailableId}
      {#if /wasapi/i.test(device.host)}
        <option value={String(device.id)} disabled={unavailable}>{device.name} ({ui.t('forge.wasapi_shared')})</option>
        {#if showExclusive}
          <option value={`${device.id}:exclusive`} disabled={unavailable}>{device.name} ({ui.t('forge.wasapi_exclusive')})</option>
        {/if}
      {:else}
        <option value={String(device.id)} disabled={unavailable}>{device.name}{device.host ? ` (${device.host})` : ''}</option>
      {/if}
    {/each}
  </select>
</label>
