import { useSyncExternalStore } from 'react';

// Текущая тема окна — класс `.dark` на <html>, который ставит app/ui-store.ts. Замена
// `useTheme()` из next-themes для компонентов, которым тема нужна в JS (тосты sonner).

function subscribe(onChange: () => void): () => void {
  const observer = new MutationObserver(onChange);
  observer.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });
  return () => observer.disconnect();
}

const snapshot = (): 'dark' | 'light' =>
  document.documentElement.classList.contains('dark') ? 'dark' : 'light';

export function useDocumentTheme(): 'dark' | 'light' {
  return useSyncExternalStore(subscribe, snapshot, () => 'light');
}
