import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';

import type {
  Acceptance,
  LicenseEvaluation,
  ModelProvenanceResponse,
  Verdict,
} from '../../api/platform';
import type { ModelDetail, ModelStatus } from '../../api/types';
import { useUi } from '../../app/ui-store';
import { stopConnectionPolling, useConnection } from '../../daemon/store';
import { setLocale } from '../../shared/lib/i18n';
import { ConfirmProvider } from '../../shared/ui/confirm-dialog';
import { Toaster } from '../../shared/ui/sonner';
import { TooltipProvider } from '../../shared/ui/tooltip';
import * as fx from '../../test/fixtures';
import * as lib from '../../test/fixtures-library';
import { connectMock, jsonResponse, wireError, type Route } from '../../test/mock-api';
import { provenanceLicenseText } from './LicenseAccept';
import { ModelsView } from './ModelsView';
import { needsLicenseAcceptance } from './library';

afterEach(() => {
  stopConnectionPolling();
  useConnection.setState({ phase: 'init', client: null, ready: null, health: null, error: null });
});

const ID = 'local-gguf';
const KEY = `model-sha256:${'cd'.repeat(32)}`;

/** A GGUF imported from a local file without `general.license`: license `unknown`. */
function gated(accepted: boolean): ModelStatus {
  return {
    record: {
      spec: {
        ...fx.models[0]!.record.spec,
        id: ID,
        display_name: 'Local GGUF',
        source: { kind: 'local', path: '/srv/models/local.gguf' },
        sha256: 'cd'.repeat(32),
        license: { spdx: null, name: 'unknown', requires_acceptance: true },
      },
      state: { state: 'ready' },
      path: '/srv/models/local.gguf',
      install: 'in_place',
      license_accepted: accepted,
      last_error: null,
      added_at: 1_765_200_000,
      updated_at: 1_765_200_000,
    },
    state: { state: 'ready' },
    loaded: null,
  };
}

function provenance(text?: string): ModelProvenanceResponse {
  return {
    model: ID,
    license: { spdx: null, name: 'unknown', requires_acceptance: true },
    license_key: KEY,
    identification: { identification: { kind: 'unknown' }, confidence: 'low', signals: [] },
    license_file: null,
    provenance: {
      source: { kind: 'local', path: '/srv/models/local.gguf' },
      files: [{ path: 'local.gguf', size: 1_000, sha256: 'cd'.repeat(32) }],
      license: { name: 'unknown', ...(text ? { text } : {}) },
      parents: [],
      operations: [],
    },
  };
}

const unknownVerdict: Verdict = {
  verdict: 'requires_confirmation',
  reasons: [
    {
      code: 'identify.unknown.no_raw',
      message: 'The license is missing or unknown; its terms are unknown; check before local use.',
      params: { op: 'local_use' },
    },
  ],
  conditions: [],
};

function evaluation(verdict: Verdict): LicenseEvaluation {
  const combined = {
    operation: 'local_use' as const,
    context: { commercial: false, will_distribute: false },
    matrix_version: '2026-12-01',
    verdict,
    inputs: [
      {
        label: ID,
        license: 'unknown',
        source_url: 'https://example.org/terms',
        license_hash: KEY,
        verdict,
      },
    ],
    conflicts: [],
  };
  return {
    operation: 'local_use',
    context: combined.context,
    allowed: false,
    needs_confirmation: verdict.verdict === 'requires_confirmation',
    forbidden: verdict.verdict === 'forbidden',
    combined,
    models: [],
  };
}

type Call = { path: string; body: unknown };

/** A daemon whose registry flips `license_accepted` when the acceptance is recorded. */
function mockDaemon(
  opts: {
    accept?: 'ok' | 'forbidden';
    verdict?: Verdict;
    text?: string;
    accepted?: boolean;
  } = {},
) {
  const state = { accepted: opts.accepted ?? false, acceptances: [] as Acceptance[] };
  const calls: Call[] = [];
  const detail = (): ModelDetail => ({
    ...gated(state.accepted),
    compatibility: null,
    compatibility_error: null,
  });
  connectMock(
    {
      '/api/v1/models': (() =>
        jsonResponse({ models: [...fx.models, gated(state.accepted)] })) as Route,
      '/api/v1/system': fx.system,
      [`/api/v1/models/${ID}`]: (() => jsonResponse(detail())) as Route,
      [`/api/v1/models/${ID}/provenance`]: provenance(opts.text),
      '/api/v1/license/acceptances': (() =>
        jsonResponse({ acceptances: state.acceptances })) as Route,
      '/api/v1/license/evaluate': (() =>
        jsonResponse(evaluation(opts.verdict ?? unknownVerdict))) as Route,
      '/api/v1/license/accept': ((u, init) => {
        calls.push({ path: u.pathname, body: JSON.parse(String(init.body)) });
        if (opts.accept === 'forbidden')
          return wireError('permission_denied', `\`${ID}\`: license forbids \`local_use\``, 403);
        const a: Acceptance = {
          license_hash: KEY,
          operation: 'local_use',
          context: { commercial: false, will_distribute: false },
          accepted_at: 1_765_300_000,
          by: 'local',
        };
        state.accepted = true;
        state.acceptances = [a];
        return jsonResponse({ accepted: [a] });
      }) as Route,
    },
    fx.readyFull,
  );
  return { calls, state };
}

function renderView() {
  return render(
    <ConfirmProvider>
      <TooltipProvider>
        <ModelsView />
        <Toaster />
      </TooltipProvider>
    </ConfirmProvider>,
  );
}

function row(id: string): HTMLElement {
  const el = document.querySelector<HTMLElement>(`[data-model="${id}"]`);
  if (!el) throw new Error(`no row ${id}`);
  return el;
}

async function openLicenseTab(id = ID) {
  fireEvent.click(within(row(id)).getByRole('button', { name: `Подробнее о ${id}` }));
  const dialog = await screen.findByRole('dialog');
  fireEvent.mouseDown(await within(dialog).findByRole('tab', { name: 'Лицензия' }));
  return dialog;
}

describe('license helpers', () => {
  it('needs acceptance only when the license requires it and it is not accepted', () => {
    expect(needsLicenseAcceptance(gated(false).record)).toBe(true);
    expect(needsLicenseAcceptance(gated(true).record)).toBe(false);
    expect(needsLicenseAcceptance(fx.models[0]!.record)).toBe(false); // license null
    expect(needsLicenseAcceptance(lib.safetensorsModel.record)).toBe(false); // permissive
  });

  it('takes the license text from the model or the nearest parent', () => {
    expect(provenanceLicenseText(null)).toBeNull();
    expect(provenanceLicenseText(provenance('MIT text').provenance)).toBe('MIT text');
    expect(provenanceLicenseText(lib.jngProvenance.provenance)).toMatch(/^Apache License/);
    expect(provenanceLicenseText(provenance().provenance)).toBeNull();
  });
});

describe('accepting a license for local use', () => {
  it('the list marks only the held-back model; the mark opens the License tab', async () => {
    mockDaemon();
    renderView();
    await screen.findByText('Local GGUF');
    expect(row('qwen3.5-2b-q4').querySelector('[data-license-pending]')).toBeNull();
    const mark = row(ID).querySelector<HTMLElement>('[data-license-pending]');
    expect(mark).toHaveTextContent('Лицензия не принята');
    fireEvent.click(mark!);
    const dialog = await screen.findByRole('dialog');
    expect(within(dialog).getByRole('tab', { name: 'Лицензия' })).toHaveAttribute(
      'aria-selected',
      'true',
    );
    expect(
      await within(dialog).findByRole('button', {
        name: 'Принять лицензию для локального использования',
      }),
    ).toBeInTheDocument();
  });

  it('a card requested by another section (the Playground) opens on the License tab', async () => {
    mockDaemon();
    useUi.setState({ modelRequest: { id: ID, tab: 'license' } });
    renderView();
    const dialog = await screen.findByRole('dialog');
    expect(within(dialog).getByRole('tab', { name: 'Лицензия' })).toHaveAttribute(
      'aria-selected',
      'true',
    );
    // The request is used once: coming back to Models later opens no card.
    expect(useUi.getState().modelRequest).toBeNull();
  });

  it('overview warns and links to the License tab', async () => {
    mockDaemon();
    renderView();
    await screen.findByText('Local GGUF');
    fireEvent.click(within(row(ID)).getByRole('button', { name: `Подробнее о ${ID}` }));
    const dialog = await screen.findByRole('dialog');
    const gate = await waitFor(() => {
      const el = dialog.querySelector<HTMLElement>('[data-license-gate]');
      if (!el) throw new Error('no gate');
      return el;
    });
    expect(gate).toHaveTextContent('«unknown»');
    fireEvent.click(within(gate).getByRole('button', { name: 'Открыть лицензию' }));
    expect(await within(dialog).findByText('Проверка локального использования')).toBeVisible();
  });

  it('shows what is accepted, needs the tick, sends local_use and refreshes the state', async () => {
    const { calls } = mockDaemon({ text: 'Custom model license v1\nNo warranty.' });
    renderView();
    await screen.findByText('Local GGUF');
    const dialog = await openLicenseTab();
    const panel = await waitFor(() => {
      const el = dialog.querySelector<HTMLElement>('[data-license-accept]');
      if (!el) throw new Error('no panel');
      return el;
    });
    // The user sees the license: its text, the terms link, the verdict for local use.
    expect(within(panel).getByText(/Custom model license v1/)).toBeInTheDocument();
    expect(within(panel).getByText(/Лицензию не удалось распознать/)).toBeInTheDocument();
    expect(await within(panel).findByText('https://example.org/terms')).toBeInTheDocument();
    expect(within(panel).getAllByText('identify.unknown.no_raw').length).toBeGreaterThan(0);
    expect(within(dialog).getByText('да · не принята')).toBeInTheDocument();

    // Never by default: the button waits for the explicit tick.
    const button = within(panel).getByRole('button', {
      name: 'Принять лицензию для локального использования',
    });
    expect(button).toBeDisabled();
    fireEvent.click(button);
    expect(calls).toEqual([]);
    fireEvent.click(
      within(panel).getByLabelText(
        'Я прочитал(а) условия и принимаю лицензию для локального использования',
      ),
    );
    expect(button).toBeEnabled();
    fireEvent.click(button);

    await waitFor(() => expect(calls).toHaveLength(1));
    expect(calls[0]).toEqual({
      path: '/api/v1/license/accept',
      body: { models: [ID], operation: 'local_use' },
    });
    expect(
      await screen.findByText(`Лицензия принята: модель ${ID} можно загружать в память`),
    ).toBeInTheDocument();
    // The record is re-read: the panel goes, the decision is listed, the list mark goes.
    await waitFor(() => expect(dialog.querySelector('[data-license-accept]')).toBeNull());
    expect(await within(dialog).findByText('да · принята')).toBeInTheDocument();
    expect(await within(dialog).findByText(/local$/, { selector: 'code' })).toBeInTheDocument();
    await waitFor(() => expect(row(ID).querySelector('[data-license-pending]')).toBeNull());
  });

  it('a refusal from the daemon is an error toast and nothing changes', async () => {
    const { calls } = mockDaemon({ accept: 'forbidden' });
    renderView();
    await screen.findByText('Local GGUF');
    const dialog = await openLicenseTab();
    fireEvent.click(
      await within(dialog).findByLabelText(
        'Я прочитал(а) условия и принимаю лицензию для локального использования',
      ),
    );
    fireEvent.click(
      within(dialog).getByRole('button', {
        name: 'Принять лицензию для локального использования',
      }),
    );
    await waitFor(() => expect(calls).toHaveLength(1));
    expect(await screen.findByText(/license forbids/)).toBeInTheDocument();
    expect(dialog.querySelector('[data-license-accept]')).not.toBeNull();
    expect(row(ID).querySelector('[data-license-pending]')).not.toBeNull();
  });

  it('a license that forbids local use offers no acceptance', async () => {
    mockDaemon({
      verdict: {
        verdict: 'forbidden',
        reasons: [{ code: 'identify.unknown.no_raw', message: 'forbidden', params: {} }],
      },
    });
    renderView();
    await screen.findByText('Local GGUF');
    const dialog = await openLicenseTab();
    expect(
      await within(dialog).findByText(
        'Лицензия запрещает локальное использование — принять её нельзя.',
      ),
    ).toBeInTheDocument();
    expect(
      within(dialog).queryByRole('button', {
        name: 'Принять лицензию для локального использования',
      }),
    ).toBeNull();
  });

  it('an accepted or permissive license shows no acceptance action', async () => {
    mockDaemon({ accepted: true });
    renderView();
    await screen.findByText('Local GGUF');
    expect(row(ID).querySelector('[data-license-pending]')).toBeNull();
    const dialog = await openLicenseTab();
    expect(await within(dialog).findByText('да · принята')).toBeInTheDocument();
    expect(dialog.querySelector('[data-license-accept]')).toBeNull();
    expect(dialog.querySelector('[data-license-gate]')).toBeNull();
  });

  it('in English and Kazakh the acceptance is translated', async () => {
    for (const [locale, button] of [
      ['en', 'Accept the license for local use'],
      ['kk', 'Лицензияны жергілікті пайдалану үшін қабылдау'],
    ] as const) {
      setLocale(locale);
      mockDaemon();
      const { unmount } = render(
        <ConfirmProvider>
          <TooltipProvider>
            <ModelsView />
          </TooltipProvider>
        </ConfirmProvider>,
      );
      await screen.findByText('Local GGUF');
      fireEvent.click(row(ID).querySelector<HTMLElement>('[data-license-pending]')!);
      const dialog = await screen.findByRole('dialog');
      expect(await within(dialog).findByRole('button', { name: button })).toBeDisabled();
      unmount();
    }
  });
});
