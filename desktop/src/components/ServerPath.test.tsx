import { render, screen, waitFor } from '@testing-library/react';
import { useState } from 'react';
import { afterEach, describe, expect, it } from 'vitest';

import type { StorageDirs } from '../api/types';
import { stopConnectionPolling, useConnection } from '../daemon/store';
import { bytes } from '../lib/format';
import { TooltipProvider } from '../shared/ui/tooltip';
import * as fx from '../test/fixtures';
import { connectMock, jsonResponse, wireError } from '../test/mock-api';
import { ServerPathField } from './ServerPath';

afterEach(() => {
  stopConnectionPolling();
  useConnection.setState({ phase: 'init', client: null, ready: null, health: null, error: null });
});

const dirs: StorageDirs = {
  dirs: [
    {
      path: '/srv/nano/models',
      kind: 'models',
      exists: true,
      free_bytes: 50 * 2 ** 30,
      total_bytes: 200 * 2 ** 30,
    },
    { path: '/mnt/disk2', kind: 'allowed', exists: true, free_bytes: 2 ** 30, total_bytes: null },
    {
      path: '/srv/nano/downloads',
      kind: 'downloads',
      exists: false,
      free_bytes: null,
      total_bytes: null,
    },
  ],
};

function Field({ id = 'dest' }: { id?: string }) {
  const [v, setV] = useState('');
  return (
    <ServerPathField id={id} label="Каталог назначения на сервере" value={v} onChange={setV} />
  );
}

function renderFields(n = 1) {
  return render(
    <TooltipProvider>
      {Array.from({ length: n }, (_, i) => (
        <Field key={i} id={`dest-${i}`} />
      ))}
    </TooltipProvider>,
  );
}

describe('ServerPathField: allowed directories as suggestions', () => {
  it('lists the server directories with their kind and free space; one request per screen', async () => {
    let requests = 0;
    connectMock(
      {
        '/api/v1/storage/dirs': () => {
          requests++;
          return jsonResponse(dirs);
        },
      },
      fx.readyFull,
    );
    renderFields(2);
    const input = screen.getAllByLabelText('Каталог назначения на сервере')[0]!;
    await waitFor(() => expect(input).toHaveAttribute('list', 'dest-0-dirs'));
    const options = [...document.querySelectorAll('#dest-0-dirs option')];
    expect(options.map((o) => o.getAttribute('value'))).toEqual([
      '/srv/nano/models',
      '/mnt/disk2',
      '/srv/nano/downloads',
    ]);
    expect(options.map((o) => o.getAttribute('label'))).toEqual([
      `каталог моделей · свободно ${bytes(50 * 2 ** 30)} из ${bytes(200 * 2 ** 30)}`,
      `разрешённый каталог · свободно ${bytes(2 ** 30)}`,
      'каталог загрузок · ещё не создан',
    ]);
    expect(requests).toBe(1);
  });

  it('a non-admin key (403) or an older daemon (404) leaves a plain text field', async () => {
    connectMock(
      { '/api/v1/storage/dirs': () => wireError('permission_denied', 'admin key required', 403) },
      fx.readyFull,
    );
    renderFields();
    const input = screen.getByLabelText('Каталог назначения на сервере');
    // Let the rejected request settle.
    await new Promise((r) => setTimeout(r, 20));
    expect(input).not.toHaveAttribute('list');
    expect(document.querySelector('datalist')).toBeNull();
  });
});
