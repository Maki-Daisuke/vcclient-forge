export function openExternal(event: MouseEvent) {
  const href = (event.currentTarget as HTMLAnchorElement).href;
  const desktop = window as Window & { vcclientForge?: unknown; wails?: { Browser?: { OpenURL?: (url: string) => void } } };
  if (desktop.wails?.Browser?.OpenURL || desktop.vcclientForge) {
    event.preventDefault();
    window.open(href, '_blank', 'noopener,noreferrer');
  }
}
