import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';

import './styles/index.css';
import { App } from './app/App';
import { applyTheme, useUi, watchSystemTheme } from './app/ui-store';

// Theme before the first frame: no flash of the wrong theme.
applyTheme(useUi.getState().theme);
watchSystemTheme();

const root = document.getElementById('root');
if (root) {
  createRoot(root).render(
    <StrictMode>
      <App />
    </StrictMode>,
  );
}
