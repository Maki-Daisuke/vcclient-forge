<script lang="ts">
  import { Dialog } from 'bits-ui';
  import { onDestroy } from 'svelte';
  import ModelImage from './ModelImage.svelte';
  import PreviewDialog from './PreviewDialog.svelte';
  import { useCatalog } from '../lib/catalog.svelte';
  import { openExternal } from '../lib/external-link';
  import { downloadSampleFiles, sampleDownloadSize, SampleIntegrityError, sampleModels, type SampleModel } from '../lib/sample-models';
  import { useSession } from '../lib/session.svelte';
  import { useUi } from '../lib/ui.svelte';

  const catalog = useCatalog();
  const session = useSession();
  const ui = useUi();
  const canVerify = typeof globalThis.crypto?.subtle?.digest === 'function';
  let { open = $bindable(false), showTrigger = true, disabled = false, onAdded }: {
    open?: boolean; showTrigger?: boolean; disabled?: boolean; onAdded?: () => void;
  } = $props();
  let download = $state.raw<AbortController | null>(null);
  let activeSampleId = $state<string | null>(null);
  let received = $state(0);
  let expected = $state<number>();
  let downloadError = $state<{ key: string; filename?: string } | null>(null);
  const busy = $derived(download !== null || session.importing);
  const needsReview = $derived(session.uploadStatus === 'uncertain' || session.uploadStatus === 'refresh_failed');
  const downloadPercent = $derived(expected ? Math.min(100, Math.floor(100 * received / expected)) : 0);
  const uploadPercent = $derived(session.uploadTotal ? Math.floor(100 * session.uploadBytes / session.uploadTotal) : 0);

  $effect(() => {
    if (!open && !busy) {
      activeSampleId = null;
      downloadError = null;
    }
  });

  onDestroy(() => download?.abort());

  async function review() {
    await session.reload();
    if (catalog.state.status === 'ready') {
      session.resetUpload();
      activeSampleId = null;
    }
  }

  async function add(sample: SampleModel) {
    if (!canVerify || busy || !session.canManageModels || needsReview) return;
    const controller = new AbortController();
    const { signal } = controller;
    activeSampleId = sample.id;
    download = controller;
    received = 0;
    expected = sampleDownloadSize(sample);
    downloadError = null;
    session.resetUpload();
    try {
      const { model, index, icon } = await downloadSampleFiles(sample, signal, bytes => { received = bytes; });
      download = null;
      if (!session.canManageModels) {
        downloadError = { key: 'upload_not_ready' };
        return;
      }
      await session.uploadModel(model, index, { name: sample.name, icon });
      if (session.uploadStatus === 'success') {
        activeSampleId = null;
        open = false;
        session.resetUpload();
        onAdded?.();
      }
    } catch (error) {
      if (signal.aborted) {
        activeSampleId = null;
      } else {
        downloadError = error instanceof SampleIntegrityError
          ? { key: 'sample_integrity_error', filename: error.filename }
          : { key: 'sample_download_error' };
      }
    } finally {
      if (download === controller) download = null;
    }
  }
</script>

{#snippet trigger()}{ui.t('forge.sample_models')}{/snippet}
<PreviewDialog title={ui.t('forge.sample_models')} trigger={showTrigger ? trigger : undefined} triggerClass="inline-link dialog-header-link" disabled={disabled || !session.canManageModels || busy} showCloseButton={false} preventClose={busy} bind:open>
  {#snippet footer()}
    {#if download}
      <button class="button" onclick={() => download?.abort()}>{ui.t('forge.cancel')}</button>
    {:else}
      <Dialog.Close class="button" disabled={busy}>{ui.t('forge.close')}</Dialog.Close>
    {/if}
  {/snippet}
  {#if needsReview}
    <p role="alert">{ui.t(session.uploadStatus === 'uncertain' ? 'forge.upload_uncertain' : 'forge.upload_refresh_failed')}</p>
    <button class="button" disabled={!session.canReload} onclick={review}>{ui.t('forge.reload_models')}</button>
  {:else}
    {#if !canVerify}
      <p role="alert">{ui.t('forge.sample_integrity_unavailable')}</p>
    {/if}
    <ul class="samples">
      {#each sampleModels as sample (sample.id)}
        {@const size = sampleDownloadSize(sample)}
        {@const isSelected = activeSampleId === sample.id}
        {@const isActive = isSelected && busy}
        <li class="sample" class:sample-active={isActive}>
          <div class="sample-thumbnail"><ModelImage src={open ? sample.icon?.downloadUrl ?? null : null} /></div>
          <div class="sample-details">
            <h3>{sample.name}</h3>
            {#if sample.description}<p>{ui.language === 'ja' ? sample.description.ja : sample.description.en}</p>{/if}
            <p class="muted">
              {#if sample.creditUrl}
                <a href={sample.creditUrl} target="_blank" rel="noopener noreferrer" onclick={openExternal}>{sample.credit}</a>
              {:else}
                {sample.credit}
              {/if}
              · <a href={sample.sourceUrl} target="_blank" rel="noopener noreferrer" onclick={openExternal}>{ui.t('forge.sample_source')}</a>
              · <a href={sample.termsUrl} target="_blank" rel="noopener noreferrer" onclick={openExternal}>{sample.license}</a>
            </p>
            {#if isActive}
              <div class="sample-progress">
                {#if download}
                  <p class="sample-status" role="status">{ui.t(expected ? 'forge.sample_download_progress' : 'forge.sample_downloading', { percent: downloadPercent })}</p>
                  <progress value={expected && received > 0 ? received : undefined} max={expected} aria-label={ui.t('forge.sample_downloading')}></progress>
                {:else if session.uploadStatus === 'uploading'}
                  <p class="sample-status" role="status">{ui.t('forge.upload_progress', { percent: uploadPercent })}</p>
                  <progress value={session.uploadTotal && session.uploadBytes > 0 ? session.uploadBytes : undefined} max={session.uploadTotal || undefined} aria-label={ui.t('forge.upload_progress_label')}></progress>
                {:else if session.uploadStatus === 'registering'}
                  <p class="sample-status" role="status">{ui.t('forge.upload_registering')}</p>
                  <progress aria-label={ui.t('forge.upload_registering')}></progress>
                {/if}
              </div>
            {:else}
              {#if isSelected && downloadError}
                <p class="sample-error" role="alert">{ui.t('forge.' + downloadError.key, { file: downloadError.filename })}</p>
              {:else if isSelected && session.uploadError}
                <p class="sample-error" role="alert">{ui.t('forge.upload_failed')} {ui.t('forge.write_error_' + session.uploadError.code, { status: session.uploadError.status })} {session.uploadError.detail ?? ''}</p>
              {/if}
              <button class="button small" disabled={!canVerify || busy || !session.canManageModels} onclick={() => add(sample)}>
                {ui.t(size == null ? 'forge.sample_add' : 'forge.sample_add_with_size', { size: size == null ? '' : Math.round(size / 1_000_000) })}
              </button>
            {/if}
          </div>
        </li>
      {/each}
    </ul>
  {/if}
</PreviewDialog>

<style>
  .samples { list-style: none; padding: 0; margin: 0; display: grid; gap: 10px; }
  .sample { display: flex; align-items: flex-start; gap: 12px; padding: 12px; border: 1px solid var(--border); border-radius: 6px; }
  .sample.sample-active { border-color: var(--accent); background: var(--accent-soft); }
  .sample-thumbnail { width: 56px; height: 56px; flex: 0 0 56px; overflow: hidden; border-radius: 5px; }
  .sample-thumbnail :global(img) { width: 100%; height: 100%; object-fit: cover; }
  .sample-details { flex: 1; min-width: 0; }
  .sample-details h3, .sample-details p { margin: 0 0 6px; }
  .sample-progress { display: grid; gap: 6px; padding-top: 2px; }
  .sample-details .sample-status { margin: 0; font-size: .78rem; line-height: 1.4; }
  .sample-details .sample-error { margin: 0 0 8px; font-size: .8rem; line-height: 1.5; color: var(--danger); }
</style>
