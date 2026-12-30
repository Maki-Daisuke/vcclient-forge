<script lang="ts">
  import { useCatalog } from '../lib/catalog.svelte';
  import { useSession } from '../lib/session.svelte';
  import { useUi } from '../lib/ui.svelte';
  import { computeDeviceLabel } from '../lib/compute-device';
  import PendingIndicator from './PendingIndicator.svelte';

  const catalog = useCatalog();
  const session = useSession();
  const ui = useUi();
  const id = $derived(session.missingComputeDevice ? null : (session.settings?.gpuDevice ?? null));
  const hasSelection = $derived(session.settings?.gpuDevice != null);
  const state = $derived(catalog.computeDeviceState);
  const devices = $derived(state.status === 'ready' ? state.devices : []);
  const canProbe = $derived(catalog.models.some(model => model.status === 'ready'));
  const value = $derived(computeDeviceLabel(id, state, (key, options) => ui.t(key, options)));
</script>

<div class="compute-field">
  <label class="select-field">
    <span>{ui.t('forge.preferred_device')} {#if !session.error && session.draft.gpuDevice !== undefined}<PendingIndicator />{/if}</span>
    <select value={id === null ? '' : String(id)} title={session.active === true ? undefined : value}
      disabled={!session.canConfigure || !session.settings?.inputMode || !hasSelection || state.status !== 'ready'}
      onchange={event => session.selectComputeDevice(Number(event.currentTarget.value))}>
      {#if id === null}<option value="" disabled>—</option>{/if}
      {#if id !== null && !devices.some(device => device.id === id)}<option value={String(id)} disabled>{value}</option>{/if}
      {#each devices as device (device.id)}<option value={String(device.id)}>{device.name}</option>{/each}
    </select>
  </label>
  <button class="button small" disabled={!session.canConfigure || !session.settings?.inputMode || state.status !== 'ready' || !canProbe}
    aria-busy={session.computeSelecting} onclick={() => session.autoSelectComputeDevice()}>
    {#if session.computeSelecting}<span class="pending-spinner" aria-hidden="true"></span>{/if}
    {ui.t(session.computeSelecting ? 'forge.compute_selecting' : 'forge.compute_auto_select')}
  </button>
</div>
{#if session.computeSelectError}
  <p class="muted" role="alert">{ui.t(session.computeSelectError.code === 'timeout' ? 'forge.compute_select_timeout' : 'forge.compute_select_error')}</p>
{/if}

<style>
  .compute-field { display: flex; align-items: end; gap: 10px; }
  .compute-field .select-field { flex: 1; }
  .compute-field .button { margin-bottom: 14px; flex: none; }
</style>
