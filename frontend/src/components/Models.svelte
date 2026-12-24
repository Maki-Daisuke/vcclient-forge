<script lang="ts">
  import { Trash2, SlidersHorizontal, RefreshCw } from '@lucide/svelte';
  import { Dialog, Tooltip } from 'bits-ui';
  import { onDestroy, untrack } from 'svelte';
  import PreviewDialog from './PreviewDialog.svelte';
  import CheckField from './CheckField.svelte';
  import RangeField from './RangeField.svelte';
  import UploadDialog from './UploadDialog.svelte';
  import SampleModelsDialog from './SampleModelsDialog.svelte';
  import CatalogStatus from './CatalogStatus.svelte';
  import ModelImage from './ModelImage.svelte';
  import PendingIndicator from './PendingIndicator.svelte';
  import VoiceControls from './VoiceControls.svelte';
  import { useUi } from '../lib/ui.svelte';
  import { useCatalog } from '../lib/catalog.svelte';
  import { useSession } from '../lib/session.svelte';
  import { embedderSelectOptions } from '../lib/settings';
  import type { ApiError } from '../lib/api-error';
  import type { ModelSummary } from '../lib/catalog';
  const ui = useUi();
  const catalog = useCatalog();
  const session = useSession();
  const currentModel = $derived(session.currentModel);
  const modelSettings = $derived(session.modelSettings);
  const boostDisabled = $derived(
    !session.canConfigure || !session.settings?.inputMode || currentModel?.status !== 'ready' || session.boostModeRequiresFcpe,
  );
  const boostTooltip = $derived(
    !currentModel
      ? undefined
      : session.active === true
        ? ui.t('forge.client_processing_stopped')
        : session.active === false && session.boostModeRequiresFcpe
          ? ui.t('forge.boost_mode_macos_fcpe_only')
          : ui.t('forge.boost_mode_hint'),
  );
  let initialCatalogChecked = false;
  let initialSamplesOpen = $state(false);
  let editOpen = $state(false);
  let editModelId = $state<string | null>(null);
  let editName = $state('');
  let editEmbedder = $state('');
  let editInputPitch = $state(0);
  let editIcon = $state<File | null>(null);
  let initialInputPitch = 0;
  let wasEditOpen = false;
  let editSaved = false;
  let iconPreviewUrl = $state<string | null>(null);
  let confirmOpen = $state(false);
  let reordering = $state(false);
  let order = $state<string[]>([]);
  let dragged = $state<number | null>(null);
  const displayedModels = $derived(reordering
    ? order.map(id => catalog.models.find(model => model.id === id)).filter((model): model is ModelSummary => model !== undefined)
    : catalog.models);
  const selectedPosition = $derived(currentModel ? displayedModels.findIndex(model => model.id === currentModel.id) : -1);
  const deleteReason = $derived(session.active === true ? ui.t('forge.delete_stop_first') : ui.t('forge.model_operation_wait'));
  const embedderOptions = $derived(embedderSelectOptions(ui.t('forge.sample_rate_auto')));
  const embedderChanged = $derived(editEmbedder !== '' && editEmbedder !== (currentModel?.settings?.embedder ?? 'auto'));
  const embedderDisabled = $derived(
    !session.canManageModels || currentModel?.status !== 'ready' || session.active === true,
  );
  const validIcon = $derived(!editIcon || (editIcon.size > 0 && /\.(png|jpe?g|webp|gif|avif|bmp)$/i.test(editIcon.name)
    && (!editIcon.type || editIcon.type.startsWith('image/'))));
  const inputPitchChanged = $derived(editInputPitch !== (currentModel?.settings?.inputPitch ?? 0));
  const editChanged = $derived(
    editName !== (currentModel?.name ?? '') || editIcon !== null || embedderChanged || inputPitchChanged,
  );

  $effect(() => {
    if (initialCatalogChecked || catalog.state.status !== 'ready') return;
    initialCatalogChecked = true;
    initialSamplesOpen = catalog.models.length === 0;
  });

  $effect(() => {
    if (editOpen && !wasEditOpen) {
      wasEditOpen = true;
      editSaved = false;
      const model = untrack(() => session.currentModel);
      editModelId = model?.id ?? null;
      editName = model?.name ?? '';
      editEmbedder = model?.settings?.embedder ?? 'auto';
      editInputPitch = model?.settings?.inputPitch ?? 0;
      initialInputPitch = editInputPitch;
      editIcon = null;
      session.modelInfoError = null;
    } else if (!editOpen && wasEditOpen) {
      wasEditOpen = false;
      if (!editSaved && editModelId !== null) {
        session.revertInputPitchPreview(editModelId, initialInputPitch);
      }
    }
  });

  onDestroy(() => {
    if (wasEditOpen && !editSaved && editModelId !== null) {
      session.revertInputPitchPreview(editModelId, initialInputPitch);
    }
  });

  function handleInputPitchChange(value: number) {
    editInputPitch = value;
    if (editModelId !== null && session.active === true && session.sessionState?.snapshot?.modelId === editModelId) {
      session.previewInputPitch(editModelId, value);
    }
  }

  $effect(() => {
    const file = editOpen && validIcon ? editIcon : null;
    const url = file ? URL.createObjectURL(file) : null;
    iconPreviewUrl = url;
    return () => { if (url) URL.revokeObjectURL(url); };
  });

  async function saveModelInfo() {
    if (editModelId === null || !validIcon || !editChanged || !editName.trim()) return;
    if (embedderChanged && session.active === true) return;
    if (await session.saveModelInfo(editModelId, editName, editIcon, editEmbedder, editInputPitch)) {
      editSaved = true;
      editOpen = false;
    }
  }

  function beginReorder() {
    if (!session.canOrganizeModels) return;
    session.modelOperationError = null;
    order = catalog.models.map(model => model.id);
    reordering = true;
  }

  function moveModel(from: number, to: number) {
    if (from < 0 || to < 0 || from >= order.length || to >= order.length || from === to) return;
    const next = [...order];
    const [id] = next.splice(from, 1);
    next.splice(to, 0, id);
    order = next;
  }

  async function applyOrder() {
    if (await session.organizeModels(order)) reordering = false;
  }

  async function deleteModel() {
    if (!currentModel || !session.canDeleteModel) return;
    const id = currentModel.id;
    confirmOpen = false;
    editOpen = false;
    await session.deleteModel(id);
  }

  function isUnsupportedOperation(error: ApiError): boolean {
    if (error.status === 405) return true;
    return error.status === 404 && (error.backendCode === 'not_found' || !error.detail || error.detail === 'Not Found');
  }

  function modelName(model: ModelSummary, position?: number) {
    return model.name || (position !== undefined ? ui.t('common.model_editor.slot', { number: position }) : model.id);
  }
</script>

<section class="panel models-panel" aria-labelledby="models-title" aria-busy={catalog.state.status === 'loading'}>
  <div class="section-heading">
    <h2 id="models-title">{ui.t('forge.model_selection')}</h2>
    <div class="button-row">
      {#if reordering}
        <span class="reorder-hint">{ui.t('forge.reorder_hint')}</span>
        <button class="button primary action-primary" disabled={!session.canOrganizeModels} onclick={applyOrder}>{ui.t('forge.reorder_confirm')}</button>
        <button class="button" disabled={session.organizing} onclick={() => { reordering = false; session.modelOperationError = null; }}>{ui.t('forge.cancel')}</button>
      {:else}
        <button class="button" disabled={!session.canReload} onclick={() => session.reload()}>
          <RefreshCw size={16} />{ui.t('forge.reload_models')}
        </button>
        <UploadDialog />
        <button class="button" disabled={!session.canOrganizeModels || catalog.models.length < 2} onclick={beginReorder}>{ui.t('forge.reorder')}</button>
      {/if}
    </div>
  </div>
  <CatalogStatus />
  {#if initialSamplesOpen}
    <SampleModelsDialog bind:open={initialSamplesOpen} showTrigger={false} />
  {/if}
  {#if session.modelOperationError}
    <p role="alert">{isUnsupportedOperation(session.modelOperationError) ? ui.t('forge.model_operation_restart') : `${ui.t('forge.model_operation_failed')} ${session.modelOperationError.detail ?? ''}`}</p>
  {/if}
  {#if catalog.models.length > 0}
    <Tooltip.Provider delayDuration={0}>
    <div class="model-cards">
      {#each displayedModels as model, position (model.id)}
        <Tooltip.Root disabled={session.active !== true || model.status !== 'ready' || reordering}>
        <Tooltip.Trigger>
        {#snippet child({ props })}
        <!-- svelte-ignore a11y_no_noninteractive_tabindex: The disabled model card's explanation must be keyboard accessible. -->
        <div {...props} class="model-card-wrapper" class:draggable-model={reordering} class:selection-blocked={session.active === true && model.status === 'ready' && !reordering} draggable={reordering} role="group" aria-label={modelName(model, position + 1)} tabindex={session.active === true && model.status === 'ready' && !reordering ? 0 : -1}
          ondragstart={(event) => { if (reordering) { dragged = position; event.dataTransfer?.setData('text/plain', model.id); } }}
          ondragend={() => dragged = null}
          ondragover={(event) => { if (reordering) event.preventDefault(); }}
          ondrop={(event) => { event.preventDefault(); if (reordering && dragged !== null) moveModel(dragged, position); dragged = null; }}>
        <button
          class:selected={model.id === session.currentModelId}
          class="model-card"
          disabled={(!reordering && !session.canConfigure) || model.status !== 'ready'}
          aria-disabled={reordering ? 'true' : undefined}
          onclick={() => { if (!reordering) session.selectModel(model.id); }}
          aria-label={modelName(model, position + 1)}
          aria-current={model.id === session.currentModelId ? 'true' : undefined}
          aria-busy={!session.error && session.draft.currentModelId === model.id}
        >
          <span class="slot-number">{position + 1}</span>
          {#if !session.error && session.draft.currentModelId === model.id}<span class="model-pending"><PendingIndicator /></span>{/if}
          <ModelImage src={model.imageUrl} />
          <span class="model-name" title={modelName(model, position + 1)}>{modelName(model, position + 1)}</span>
          {#if model.status !== 'ready'}
            <span class="tag">{ui.t(`forge.model_status_${model.status}`)}</span>
          {/if}
        </button>
        </div>
        {/snippet}
        </Tooltip.Trigger>
        <Tooltip.Portal>
          <Tooltip.Content class="model-card-tooltip" role="tooltip" side="bottom" sideOffset={6}>{ui.t('forge.model_switch_stop_first')}</Tooltip.Content>
        </Tooltip.Portal>
        </Tooltip.Root>
      {/each}
    </div>
    </Tooltip.Provider>
  {/if}
<div class="selected-model-layout">
  <div class="selected-model-info">
    <div class="portrait">
      {#if currentModel}
        <ModelImage src={currentModel.imageUrl} alt={modelName(currentModel, selectedPosition + 1)} />
      {:else}
        <span class="muted">{ui.t('common.model.not_selected')}</span>
      {/if}
    </div>
    {#if !currentModel && catalog.state.status === 'ready' && catalog.models.length > 0 && catalog.currentModelId !== null}
      <p class="model-message">{ui.t('forge.current_model_unavailable', { id: catalog.currentModelId })}</p>
    {/if}
  </div>
  <div class="selected-model-controls">
<div class="model-heading">
  <h2>{currentModel ? `${selectedPosition + 1}. ${modelName(currentModel, selectedPosition + 1)}` : ui.t('common.model.not_selected')}</h2>
  {#if currentModel}
    <div class="tags">
      {#each currentModel.tags as tag}<span class="tag">{tag}</span>{/each}
      {#if currentModel.status !== 'ready'}<span class="tag">{ui.t(`forge.model_status_${currentModel.status}`)}</span>{/if}
    </div>
  {/if}
  <div class="model-heading-actions">
    <span class="model-boost-toggle">
      <CheckField
        label={ui.t('forge.boost_mode')}
        checked={modelSettings?.boostMode ?? null}
        disabled={boostDisabled}
        tooltip={boostTooltip}
        onchange={value => session.setBoostMode(value)}
      />
    </span>
    <PreviewDialog title={ui.t('forge.edit_model_info')} disabled={!currentModel} showCloseButton={false} preventClose={session.modelInfoSaving} bind:open={editOpen}>
    {#snippet trigger()}<SlidersHorizontal size={15} />{ui.t('common.advanced_area.advanced_settings')}{/snippet}
    <label class="select-field"><span>{ui.t('common.voice_character_editor.name')}</span><input bind:value={editName} disabled={!session.canManageModels || currentModel?.status !== 'ready'} /></label>
    <label class="select-field"><span>{ui.t('common.voice_character_editor.select_icon')}</span><input type="file" accept=".png,.jpg,.jpeg,.webp,.gif,.avif,.bmp" disabled={!session.canManageModels || currentModel?.status !== 'ready'} onchange={event => { editIcon = event.currentTarget.files?.[0] ?? null; }} /></label>
    {#if iconPreviewUrl}<img class="model-icon-preview" src={iconPreviewUrl} alt={ui.t('common.voice_character_edit_dialog.new_icon')} />{/if}
    <label class="select-field">
      <span>{ui.t('forge.embedder')}</span>
      <select bind:value={editEmbedder} disabled={embedderDisabled}>
        {#each embedderOptions as option}<option value={option.value}>{option.label}</option>{/each}
      </select>
    </label>
    <p class="muted field-hint">{ui.t(session.active === true ? 'forge.embedder_stopped' : 'forge.embedder_hint')}</p>
    <RangeField label={ui.t('forge.input_pitch')} value={editInputPitch} min={-12} max={12} step={1}
      disabled={!session.canManageModels || currentModel?.status !== 'ready'}
      onchange={handleInputPitchChange} oncommit={() => session.flushInputPitchPreview()} />
    <p class="muted field-hint">{ui.t('forge.input_pitch_hint')}</p>
    {#if !validIcon}<p role="alert">{ui.t('forge.model_icon_invalid')}</p>{/if}
    {#if session.modelInfoError}<p role="alert">{ui.t('forge.model_info_save_failed')}</p>{/if}
    {#if session.modelInfoSaving}<p role="status">{ui.t('forge.model_info_saving')}</p>{/if}
    {#snippet footer()}
    <Dialog.Root bind:open={confirmOpen}>
      <span class="start-button-wrapper delete-button-wrapper">
        <Dialog.Trigger class="button danger" aria-disabled={!session.canDeleteModel} aria-describedby={!session.canDeleteModel ? 'delete-reason' : undefined}
          onclick={(event: MouseEvent) => { if (!session.canDeleteModel) event.preventDefault(); }}>
          <Trash2 size={16} />{ui.t('forge.delete_model')}
        </Dialog.Trigger>
        {#if !session.canDeleteModel}<span id="delete-reason" class="start-tooltip" role="tooltip">{deleteReason}</span>{/if}
      </span>
      <Dialog.Portal>
        <Dialog.Overlay class="dialog-overlay" />
        <Dialog.Content class="dialog-content delete-confirm-dialog">
          <header class="dialog-header"><Dialog.Title class="dialog-title">{ui.t('forge.delete_confirm')}</Dialog.Title></header>
          <div class="dialog-body">
            <Dialog.Description>{ui.t('forge.delete_confirm_description')}</Dialog.Description>
          </div>
          <footer class="dialog-footer">
            <button class="button danger" disabled={!session.canDeleteModel} onclick={deleteModel}>{ui.t('forge.delete_action')}</button>
            <Dialog.Close class="button" disabled={session.organizing}>{ui.t('forge.cancel')}</Dialog.Close>
          </footer>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
    <button class="button primary action-primary" disabled={!session.canManageModels || currentModel?.status !== 'ready' || !editChanged || !editName.trim() || !validIcon || (embedderChanged && session.active === true)} onclick={saveModelInfo}>{ui.t('common.voice_character_editor.save')}</button>
    <Dialog.Close class="button" disabled={session.modelInfoSaving}>{ui.t('forge.cancel')}</Dialog.Close>
    {/snippet}
  </PreviewDialog>
  </div>
</div>
  <VoiceControls />
  </div>
</div>
</section>

<style>
  .field-hint { margin: -6px 0 4px; font-size: .78rem; }
  .model-heading-actions { margin-inline-start: auto; display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }
  .model-boost-toggle :global(.check-field) { margin: 0; white-space: nowrap; }
  .model-boost-toggle :global(.start-tooltip) { inset-inline-start: auto; inset-inline-end: 0; }
</style>
