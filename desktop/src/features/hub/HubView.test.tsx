import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';

import type { EnqueueDownloadBody } from '../../api/platform';
import { stopConnectionPolling } from '../../daemon/store';
import { setLocale } from '../../shared/lib/i18n';
import { ConfirmProvider } from '../../shared/ui/confirm-dialog';
import { TooltipProvider } from '../../shared/ui/tooltip';
import * as fx from '../../test/fixtures';
import { hardwareSmall, hubSources, planResponse } from '../../test/fixtures-hub';
import { connectMock, jsonResponse, type Route } from '../../test/mock-api';
import { downloadRunning, hubModel, license409, searchPage } from '../../test/platform-fixtures';
import { HubView } from './HubView';
import { defaultVariant, roughFit } from './ModelCardDialog';

const MODEL_PATH = `/api/v1/hub/models/huggingface/${encodeURIComponent(hubModel.card.id)}`;

function connect(extra: Record<string, unknown> = {}) {
  const searches: URL[] = [];
  const search: Route = (url) => {
    searches.push(url);
    return jsonResponse(searchPage);
  };
  connectMock(
    {
      '/api/v1/hub/sources': hubSources,
      '/api/v1/hub/search': search,
      [MODEL_PATH]: hubModel,
      '/api/v1/hub/plan': planResponse,
      '/api/v1/hardware/report': hardwareSmall,
      ...extra,
    },
    fx.readyFull,
  );
  return { searches };
}

function renderView() {
  return render(
    <TooltipProvider>
      <ConfirmProvider>
        <HubView />
      </ConfirmProvider>
    </TooltipProvider>,
  );
}

async function searchAndOpen(q: string, submit: RegExp, open = true) {
  fireEvent.change(await screen.findByLabelText(/^(Поиск|Search)$/), { target: { value: q } });
  fireEvent.click(screen.getByRole('button', { name: submit }));
  const link = await screen.findByRole('button', { name: 'SmolLM2-135M' });
  if (open) fireEvent.click(link);
}

/** Radix tabs switch on mousedown. */
function tab(name: RegExp | string) {
  const el = screen.getByRole('tab', { name });
  fireEvent.mouseDown(el, { button: 0 });
}

afterEach(() => stopConnectionPolling());

describe('HubView', () => {
  it('searches the chosen source and lists the results', async () => {
    const { searches } = connect();
    renderView();
    await searchAndOpen('smol', /^Найти$/, false);
    const row = document.querySelector<HTMLElement>(`[data-hub-model="${hubModel.card.id}"]`)!;
    expect(within(row).getByText('apache-2.0')).toBeInTheDocument();
    expect(within(row).getByText('safetensors')).toBeInTheDocument();
    expect(within(row).getByText('text-generation')).toBeInTheDocument();
    const q = searches[0]!.searchParams;
    expect(q.get('source')).toBe('huggingface');
    expect(q.get('q')).toBe('smol');
    expect(q.get('sort')).toBe('downloads');
    expect(q.has('format')).toBe(false);
    // No cursor: no "load more".
    expect(screen.queryByRole('button', { name: 'Показать ещё' })).toBeNull();
    // Without a token the source says so.
    expect(screen.getByText('без токена — только публичные модели')).toBeInTheDocument();
  });

  it('the card shows where the parameter count comes from and the license verdict', async () => {
    connect();
    renderView();
    await searchAndOpen('smol', /^Найти$/);
    const dialog = await screen.findByRole('dialog');
    const params = await within(dialog).findByText('подсчитано по файлам');
    expect(params.closest('[data-param-source]')).toHaveAttribute('data-param-source', 'counted');
    expect(within(dialog).getByText('134,5 млн')).toBeInTheDocument();
    expect(within(dialog).getAllByText('разрешено').length).toBeGreaterThan(0);
    expect(within(dialog).getByText(/опознана \(уверенно\)/)).toBeInTheDocument();
    // nano-runtime is marked as pending.
    expect(within(dialog).getByText(/nano-runtime · рантайм в разработке/)).toBeInTheDocument();
    // The rough RAM fit is labelled as such and uses the server RAM.
    expect(within(dialog).getByText(/Грубая оценка/)).toBeInTheDocument();
    expect(await within(dialog).findByText('вероятно поместится')).toBeInTheDocument();
  });

  it('an estimated parameter count is visibly marked', async () => {
    const estimated = {
      ...hubModel,
      card: { ...hubModel.card, params: { value: 7e9, source: 'estimate' as const } },
    };
    connect({ [MODEL_PATH]: estimated });
    renderView();
    await searchAndOpen('smol', /^Найти$/);
    const dialog = await screen.findByRole('dialog');
    const badge = await within(dialog).findByText('оценка');
    expect(badge.closest('[data-param-source]')).toHaveAttribute('data-param-source', 'estimate');
  });

  it('download: 409 → license dialog → the second POST accepts the license', async () => {
    const bodies: EnqueueDownloadBody[] = [];
    const enqueue: Route = (_url, init) => {
      bodies.push(JSON.parse(String(init.body)) as EnqueueDownloadBody);
      return bodies.length === 1
        ? jsonResponse(license409, 409)
        : jsonResponse(downloadRunning, 202);
    };
    connect({ '/api/v1/downloads': enqueue });
    renderView();
    await searchAndOpen('smol', /^Найти$/);
    await screen.findByRole('dialog');
    tab('Скачать');
    // The plan from the daemon: total, unknown sizes, default destination and its free space.
    expect(await screen.findByText(/Всего: 256,6 МиБ/)).toBeInTheDocument();
    expect(screen.getByText(/размер 1 файла неизвестен/)).toBeInTheDocument();
    expect(screen.getByText('места хватает (с запасом 512 МиБ)')).toBeInTheDocument();
    // The registry id placeholder follows the daemon's default rule.
    expect(screen.getByLabelText('Идентификатор в библиотеке')).toHaveAttribute(
      'placeholder',
      'smollm2-135m',
    );
    // A custom destination: free space of its volume (longest mount prefix).
    fireEvent.change(screen.getByLabelText('Каталог загрузки на сервере'), {
      target: { value: '/mnt/fast/models' },
    });
    expect(await screen.findByText(/Том \/mnt\/fast: свободно 700 ГиБ/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Скачать на сервер' }));
    const ok = await screen.findByRole('button', { name: 'Принять и продолжить' });
    fireEvent.click(document.getElementById('license-confirm-check')!);
    fireEvent.click(ok);
    await waitFor(() => expect(bodies).toHaveLength(2));
    expect(bodies[0]!.accept_license).toBe(false);
    expect(bodies[1]!.accept_license).toBe(true);
    expect(bodies[1]).toMatchObject({
      source: 'huggingface',
      id: hubModel.card.id,
      revision: hubModel.card.sha,
      variant: 'safetensors:BF16',
      destination: '/mnt/fast/models',
      commercial: false,
    });
  });

  it('url and local sources explain what the identifier is instead of searching', async () => {
    connect();
    renderView();
    const pick = async (name: string) => {
      fireEvent.keyDown(await screen.findByRole('combobox', { name: 'Источник' }), {
        key: 'Enter',
      });
      fireEvent.keyDown(await screen.findByRole('option', { name }), { key: 'Enter' });
    };
    await pick('По ссылке (URL)');
    expect(await screen.findByLabelText('Ссылка на файл или каталог модели')).toBeInTheDocument();
    expect(screen.getByText(/поиска у этого источника нет/)).toBeInTheDocument();
    expect(screen.queryByRole('search')).toBeNull();
    await pick('На сервере');
    expect(await screen.findByLabelText('Путь к модели на сервере')).toBeInTheDocument();
    expect(screen.getByText(/импортируют в «Моих моделях»/)).toBeInTheDocument();
  });

  it('renders in English without Cyrillic', async () => {
    setLocale('en');
    connect();
    renderView();
    await searchAndOpen('smol', /^Search$/);
    const dialog = await screen.findByRole('dialog');
    await within(dialog).findByText('counted from the files');
    await within(dialog).findByText('likely fits');
    expect(document.body.textContent).not.toMatch(/[А-Яа-яЁё]/);
    tab('Download');
    await screen.findByText(/Total:/);
    expect(document.body.textContent).not.toMatch(/[А-Яа-яЁё]/);
  });
});

describe('hub helpers', () => {
  it('roughFit compares weights with the server RAM', () => {
    expect(roughFit(1, 10, 20)).toBe('likely');
    expect(roughFit(9, 10, 20)).toBe('tight');
    expect(roughFit(25, 10, 20)).toBe('no');
    expect(roughFit(null, 10, 20)).toBe('unknown');
    expect(roughFit(5, null, null)).toBe('unknown');
  });

  it('defaultVariant prefers a complete GGUF Q4_K_M', () => {
    const v = (
      id: string,
      format: 'gguf' | 'safetensors',
      quantization: string,
      complete = true,
    ) => ({
      id,
      format,
      quantization,
      nominal_bits: null,
      bits_per_weight: null,
      dir: '',
      files: [],
      total_bytes: null,
      complete,
      float_weights: false,
    });
    expect(defaultVariant([])).toBe('none');
    expect(
      defaultVariant([
        v('a', 'gguf', 'Q8_0'),
        v('b', 'gguf', 'Q4_K_M'),
        v('c', 'safetensors', 'BF16'),
      ]),
    ).toBe('b');
    expect(defaultVariant([v('a', 'gguf', 'Q4_K_M', false), v('b', 'gguf', 'Q8_0')])).toBe('b');
  });
});
