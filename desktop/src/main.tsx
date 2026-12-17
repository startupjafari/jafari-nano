import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';

import './styles/index.css';
import { App } from './app/App';
import { applyTheme, useUi, watchHash, watchSystemTheme } from './app/ui-store';
import { setLocale } from './shared/lib/i18n';

// Theme and language before the first frame: no flash of the wrong theme or language.
applyTheme(useUi.getState().theme);
setLocale(useUi.getState().language);
watchSystemTheme();
watchHash();

const root = document.getElementById('root');
if (root) {
  createRoot(root).render(
    <StrictMode>
      <App />
    </StrictMode>,
  );
}
