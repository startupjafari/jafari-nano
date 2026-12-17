import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';

import type { DownloadEvent, DownloadSettings } from '../../api/platform';
import { stopConnectionPolling } from '../../daemon/store';
import { setLocale } from '../../shared/lib/i18n';
import { ConfirmProvider } from '../../shared/ui/confirm-dialog';
import { TooltipProvider } from '../../shared/ui/tooltip';
import * as fx from '../../test/fixtures';
import { downloadCompleted } from '../../test/fixtures-hub';
import { connectMock, jsonResponse, type Route } from '../../test/mock-api';
import { downloadRunning } from '../../test/platform-fixtures';
import { DownloadsView, limitsBody } from './DownloadsView';

const settings: DownloadSettings = {
  max_concurrent_files: 3,
  max_files_per_download: 2,
  rate_limit_bps: null,
};

/** An SSE body the test writes `data:` frames into. */
function eventStream() {
  const enc = new TextEncoder();
  let ctl!: ReadableStreamDefaultController<Uint8Array>;
  const body = new ReadableStream<Uint8Array>({
    start(c) {
      ctl = c;
    },
  });
  return {
    response: new Response(body, { status: 200, headers: { 'content-type': 'text/event-stream' } }),
    send: (e: DownloadEvent) => ctl.enqueue(enc.encode(`data: ${JSON.stringify(e)}\n\n`)),
  };
}

function connect(extra: Record<string, unknown> = {}) {
  const stream = eventStream();
  const calls: { path: string; method: string; body: unknown }[] = [];
  const log =
    (answer: () => Response): Route =>
    (url, init) => {
      calls.push({
        path: url.pathname,
        method: init.method ?? 'GET',
        body: init.body ? JSON.parse(String(init.body)) : null,
      });
      return answer();
    };
  connectMock(
    {
      '/api/v1/downloads': log(() =>
        jsonResponse({ downloads: [downloadRunning, downloadCompleted], settings }),
      ),
      '/api/v1/downloads/events': () => stream.response,
      '/api/v1/downloads/dl-1/pause': log(() =>
        jsonResponse({ ...downloadRunning, state: 'paused' }),
      ),
      '/api/v1/downloads/dl-2': log(() => jsonResponse({ removed: true, was: 'completed' })),
      '/api/v1/downloads/settings': log(() =>
        jsonResponse({ ...settings, max_concurrent_files: 4 }),
      ),
      ...extra,
    },
    fx.readyFull,
  );
  return { stream, calls };
}

function renderView() {
  return render(
    <TooltipProvider>
      <ConfirmProvider>
        <DownloadsView />
      </ConfirmProvider>
    </TooltipProvider>,
  );
}

const card = (state: string) => document.querySelector<HTMLElement>(`[data-download="${state}"]`)!;

afterEach(() => stopConnectionPolling());

describe('DownloadsView', () => {
  it('snapshot, then live progress from the event stream', async () => {
    const { stream } = connect();
    renderView();
    await screen.findAllByText('smollm2-135m');
    expect(await screen.findByText('Обновляется вживую')).toBeInTheDocument();
    const running = card('running');
    const progress = () => running.querySelector('[data-progress]')!;
    expect(progress()).toHaveTextContent(/^100 Б из 1\s?000 Б · 10 %$/);

    act(() =>
      stream.send({
        type: 'progress',
        job: 'dl-1',
        bytes_done: 500,
        total: 1000,
        speed_bps: 2048,
        eta_secs: 90,
      }),
    );
    await waitFor(() => expect(progress()).toHaveTextContent(/^500 Б из 1\s?000 Б · 50 %$/));
    expect(running.querySelector('[data-speed]')).toHaveTextContent(/^Скорость 2(,0)? КиБ\/с$/);
    expect(running.querySelector('[data-eta]')).toHaveTextContent(/^Осталось /);
    expect(within(running).getByRole('progressbar')).toBeInTheDocument();

    // The finished one shows its registration and the files.
    const done = card('completed');
    expect(within(done).getByText('Модель зарегистрирована: qwen-0.5b')).toBeInTheDocument();
    expect(within(done).getByRole('button', { name: /Мои модели/ })).toBeInTheDocument();
    expect(within(done).getByText(`sha256 ${'bb'.repeat(32)}`)).toBeInTheDocument();
  });

  it('a daemon that sends a snapshot on the stream is not asked with GET', async () => {
    const { stream, calls } = connect();
    renderView();
    act(() =>
      stream.send({
        type: 'snapshot',
        downloads: [{ ...downloadRunning, name: 'from-snapshot' }],
        settings,
      }),
    );
    expect(await screen.findByText('from-snapshot')).toBeInTheDocument();
    expect(await screen.findByText('Обновляется вживую')).toBeInTheDocument();
    // Longer than the silent-stream wait: still no GET of the list.
    await new Promise((r) => setTimeout(r, 700));
    expect(calls.filter((c) => c.path === '/api/v1/downloads')).toEqual([]);
    act(() => stream.send({ type: 'lagged', missed: 5 }));
    act(() => stream.send({ type: 'snapshot', downloads: [], settings }));
    await waitFor(() => expect(screen.queryByText('from-snapshot')).toBeNull());
    expect(calls.filter((c) => c.path === '/api/v1/downloads')).toEqual([]);
  });

  it('an older daemon (first frame is not a snapshot) is read with GET at once', async () => {
    const { stream, calls } = connect();
    renderView();
    act(() =>
      stream.send({
        type: 'progress',
        job: 'dl-1',
        bytes_done: 500,
        total: 1000,
        speed_bps: 2048,
        eta_secs: 90,
      }),
    );
    await screen.findAllByText('smollm2-135m');
    expect(calls.filter((c) => c.path === '/api/v1/downloads')).toHaveLength(1);
  });

  it('when the stream is refused (503), the list still comes with GET', async () => {
    const { calls } = connect({
      '/api/v1/downloads/events': () =>
        new Response(
          JSON.stringify({
            error: { code: 'resource_exhausted', message: 'too many', retryable: true, type: 'x' },
          }),
          { status: 503, headers: { 'content-type': 'application/json', 'retry-after': '1' } },
        ),
    });
    renderView();
    await screen.findAllByText('smollm2-135m');
    expect(calls.filter((c) => c.path === '/api/v1/downloads').length).toBeGreaterThan(0);
    expect(screen.queryByText('Обновляется вживую')).toBeNull();
  });

  it('pause posts to the download’s pause endpoint', async () => {
    const { calls } = connect();
    renderView();
    await screen.findAllByText('smollm2-135m');
    fireEvent.click(within(card('running')).getByRole('button', { name: 'Пауза' }));
    await waitFor(() =>
      expect(
        calls.some((c) => c.path === '/api/v1/downloads/dl-1/pause' && c.method === 'POST'),
      ).toBe(true),
    );
    expect(await within(card('paused')).findByText('на паузе')).toBeInTheDocument();
  });

  it('forgetting a finished download asks first and says the files stay', async () => {
    const { calls } = connect();
    renderView();
    await screen.findAllByText('qwen-0.5b');
    fireEvent.click(within(card('completed')).getByRole('button', { name: 'Убрать из списка' }));
    expect(
      await screen.findByText(/Файлы и зарегистрированная модель останутся/),
    ).toBeInTheDocument();
    const dialog = screen.getByRole('alertdialog');
    fireEvent.click(within(dialog).getByRole('button', { name: 'Убрать из списка' }));
    await waitFor(() =>
      expect(calls.some((c) => c.path === '/api/v1/downloads/dl-2' && c.method === 'DELETE')).toBe(
        true,
      ),
    );
  });

  it('limits: empty speed is sent as 0 (unlimited), numbers as given', async () => {
    const { calls } = connect();
    renderView();
    const concurrent = await screen.findByLabelText('Файлов одновременно (всего)');
    expect(concurrent).toHaveValue('3');
    fireEvent.change(concurrent, { target: { value: '4' } });
    fireEvent.click(screen.getByRole('button', { name: 'Применить' }));
    await waitFor(() =>
      expect(calls.find((c) => c.path === '/api/v1/downloads/settings')?.body).toEqual({
        max_concurrent_files: 4,
        max_files_per_download: 2,
        rate_limit_bps: 0,
      }),
    );
  });

  it('limits: an invalid value is not sent', async () => {
    const { calls } = connect();
    renderView();
    fireEvent.change(await screen.findByLabelText('Файлов одновременно (на загрузку)'), {
      target: { value: '300' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Применить' }));
    expect(await screen.findByText('Целое число от 1 до 256')).toBeInTheDocument();
    expect(calls.some((c) => c.path === '/api/v1/downloads/settings')).toBe(false);
  });

  it('renders in English without Cyrillic', async () => {
    setLocale('en');
    connect();
    renderView();
    await screen.findAllByText('smollm2-135m');
    await screen.findByText('Live updates');
    expect(document.body.textContent).not.toMatch(/[А-Яа-яЁё]/);
  });
});

describe('limitsBody', () => {
  it('maps the form to the POST semantics (0 = unlimited)', () => {
    expect(limitsBody('3', '2', '')).toEqual({
      max_concurrent_files: 3,
      max_files_per_download: 2,
      rate_limit_bps: 0,
    });
    expect(limitsBody('1', '256', '100')).toEqual({
      max_concurrent_files: 1,
      max_files_per_download: 256,
      rate_limit_bps: 102400,
    });
    expect(limitsBody('0', '2.5', '-1')).toEqual({
      max_concurrent_files: null,
      max_files_per_download: null,
      rate_limit_bps: null,
    });
  });
});
