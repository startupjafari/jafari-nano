import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';

import './styles/index.css';
import { App } from './app/App';
import { applyPlatform, applyTheme, useUi, watchSystemTheme } from './app/ui-store';

// Theme and platform before the first frame: no flash of the wrong theme.
applyPlatform();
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
