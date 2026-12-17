import { describe, expect, it } from 'vitest';

import { useUi, watchHash } from './ui-store';

describe('section in the address hash (Web UI)', () => {
  it('go() records the section in the hash; Back/edited hash switches the section', () => {
    const stop = watchHash();
    useUi.getState().go('models');
    expect(location.hash).toBe('#/models');
    location.hash = '#/hub';
    window.dispatchEvent(new HashChangeEvent('hashchange'));
    expect(useUi.getState().section).toBe('hub');
    location.hash = '#/not-a-section';
    window.dispatchEvent(new HashChangeEvent('hashchange'));
    expect(useUi.getState().section).toBe('hub');
    stop();
  });

  it('the language switch persists the choice and sets <html lang>', () => {
    useUi.getState().setLanguage('kk');
    expect(localStorage.getItem('jafari-nano.desktop.language')).toBe('"kk"');
    expect(document.documentElement.lang).toBe('kk');
    useUi.getState().setLanguage('ru');
  });
});
