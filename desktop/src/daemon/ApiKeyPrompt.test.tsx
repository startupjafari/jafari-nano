import { fireEvent, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';

import * as fx from '../test/fixtures';
import { connectMock } from '../test/mock-api';
import { ApiKeyPrompt } from './ApiKeyPrompt';
import { stopConnectionPolling, useConnection } from './store';

afterEach(() => {
  stopConnectionPolling();
  useConnection.setState({ phase: 'init', client: null, ready: null, apiKey: null });
});

const authReady = {
  ...fx.readyFull,
  capabilities: { ...fx.readyFull.capabilities, auth_required: true },
};

describe('API key prompt (daemon with api.require_auth, e.g. the Web UI)', () => {
  it('asks for the key and applies it to the connection', () => {
    connectMock({ '/health': fx.health, '/ready': authReady }, authReady);
    render(<ApiKeyPrompt />);
    expect(screen.getByText('Нужен API-ключ')).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText('API-ключ'), { target: { value: ' jnk_abc ' } });
    fireEvent.click(screen.getByRole('button', { name: 'Применить' }));
    expect(useConnection.getState().apiKey).toBe('jnk_abc');
  });

  it('stays hidden when the daemon does not require a key', () => {
    connectMock({}, fx.readyFull);
    const { container } = render(<ApiKeyPrompt />);
    expect(container).toBeEmptyDOMElement();
  });
});
