import { fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { App } from '../app/App';
import { useUi } from '../app/ui-store';
import { stopConnectionPolling, useConnection } from '../daemon/store';
import { ConfirmProvider } from '../shared/ui/confirm-dialog';
import { TooltipProvider } from '../shared/ui/tooltip';
import * as fx from '../test/fixtures';
import { connectMock, jsonResponse, pending, wireError, type Route } from '../test/mock-api';
import { DashboardView } from './dashboard/DashboardView';
import { KnowledgeView } from './knowledge/KnowledgeView';
import { ModelsView } from './models/ModelsView';
import { PlaygroundView } from './playground/PlaygroundView';
import { RouterView } from './router/RouterView';
import type { ReactElement } from 'react';

const text =
  (body: string): Route =>
  () =>
    new Response(body, { status: 200 });

afterEach(() => {
  stopConnectionPolling();
  useConnection.setState({ phase: 'init', client: null, ready: null, health: null, error: null });
});

/** Group B screens use tooltips (AppShell) and confirmations (App): a direct render needs both. */
function renderB(ui: ReactElement) {
  return render(
    <ConfirmProvider>
      <TooltipProvider>{ui}</TooltipProvider>
    </ConfirmProvider>,
  );
}

describe('Models screen', () => {
  it('shows a skeleton while loading', () => {
    connectMock({ '/api/v1/models': pending, '/api/v1/system': pending }, fx.readyFull);
    renderB(<ModelsView />);
    expect(screen.getAllByRole('status', { name: 'Загрузка' }).length).toBeGreaterThan(0);
  });

  it('shows the API error with its stable code and a retry', async () => {
    connectMock(
      {
        '/api/v1/models': () => wireError('internal', 'registry is locked', 500),
        '/api/v1/system': fx.system,
      },
      fx.readyFull,
    );
    renderB(<ModelsView />);
    const alert = await screen.findByRole('alert');
    expect(alert).toHaveTextContent('registry is locked');
    expect(alert).toHaveTextContent('код: internal');
    expect(within(alert).getByRole('button', { name: 'Повторить' })).toBeInTheDocument();
  });

  it('shows an honest empty state', async () => {
    connectMock({ '/api/v1/models': { models: [] }, '/api/v1/system': fx.system }, fx.readyFull);
    renderB(<ModelsView />);
    expect(await screen.findByText('Моделей нет')).toBeInTheDocument();
  });

  it('lists registered models', async () => {
    connectMock(
      { '/api/v1/models': { models: fx.models }, '/api/v1/system': fx.system },
      fx.readyFull,
    );
    renderB(<ModelsView />);
    expect(await screen.findByText('Qwen3.5 2B Q4_K_M')).toBeInTheDocument();
  });

  it('import: an empty or relative path is a field error, not a request', async () => {
    const posts: string[] = [];
    connectMock(
      {
        '/api/v1/models': (_url: URL, init: RequestInit) => {
          if (init.method === 'POST') posts.push('add');
          return jsonResponse({ models: [] });
        },
        '/api/v1/system': fx.system,
      },
      fx.readyFull,
    );
    renderB(<ModelsView />);
    await screen.findByText('Моделей нет');
    fireEvent.click(screen.getAllByRole('button', { name: 'Импорт модели' })[0]!);
    const dialog = await screen.findByRole('dialog');
    fireEvent.click(within(dialog).getByRole('button', { name: 'Импортировать' }));
    const path = within(dialog).getByLabelText('Путь к модели на сервере');
    expect(path).toHaveAttribute('aria-invalid', 'true');
    expect(within(dialog).getByText('Укажите путь')).toBeInTheDocument();
    // The daemon decides the format (GGUF file, safetensors directory, .jng set); the UI only
    // rejects a path that can never be a server path.
    fireEvent.change(path, { target: { value: 'models/qwen' } });
    expect(within(dialog).getByText('Нужен абсолютный путь на сервере')).toBeInTheDocument();
    expect(posts).toEqual([]);
  });
});

describe('Knowledge screen', () => {
  it('shows the empty state and names the missing delete endpoints', async () => {
    connectMock({ '/api/v1/knowledge': fx.knowledgeEmpty }, fx.readyFull);
    const { container } = renderB(<KnowledgeView />);
    expect(await screen.findByText('Документов нет')).toBeInTheDocument();
    const unavailable = container.querySelector('[data-unavailable]');
    expect(unavailable).toHaveTextContent('DELETE /api/v1/knowledge/documents/{id}');
  });

  it('validates the add and search forms on the fields', async () => {
    connectMock({ '/api/v1/knowledge': fx.knowledgeEmpty }, fx.readyFull);
    renderB(<KnowledgeView />);
    await screen.findByText('Документов нет');
    fireEvent.click(screen.getByRole('button', { name: 'Текст' }));
    fireEvent.click(screen.getByRole('button', { name: 'Индексировать' }));
    expect(screen.getByLabelText('Текст')).toHaveAttribute('aria-invalid', 'true');
    expect(screen.getByText('Введите текст')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Найти' }));
    expect(screen.getByRole('textbox', { name: 'Запрос' })).toHaveAttribute('aria-invalid', 'true');
    expect(screen.getByText('Введите запрос')).toBeInTheDocument();
  });
});

describe('Router screen', () => {
  it('is unavailable without an engine and does not call the stats endpoint', () => {
    const fetchSpy = vi.fn(pending);
    connectMock({ '/api/v1/router/stats': fetchSpy }, fx.readyNoEngine);
    renderB(<RouterView />);
    expect(screen.getByText('Маршрутизатор недоступен')).toBeInTheDocument();
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it('explains the pinned-model engine (no router)', () => {
    connectMock(
      {},
      { ...fx.readyFull, capabilities: { ...fx.readyFull.capabilities, router: false } },
    );
    renderB(<RouterView />);
    expect(screen.getByText(/pinned-model/)).toBeInTheDocument();
  });

  it('shows router statistics', async () => {
    connectMock({ '/api/v1/router/stats': fx.routerStats }, fx.readyFull);
    renderB(<RouterView />);
    const decisions = await screen.findByRole('group', { name: 'Решений' });
    expect(decisions).toHaveTextContent('12');
  });
});

describe('Dashboard', () => {
  it('shows measured values and "—" (with the reason) where the API has no data', async () => {
    connectMock(
      {
        '/api/v1/system': fx.system,
        '/api/v1/hardware': fx.hardware,
        '/metrics': text(fx.metricsText),
        '/api/v1/router/stats': fx.routerStats,
        '/api/v1/jobs': { jobs: [] },
      },
      fx.readyFull,
    );
    render(<DashboardView />);
    // Tiles render with their labels at once (a skeleton in place of the number) and fill
    // in as each source answers, so wait for the value rather than for the tile.
    const model = screen.getByRole('group', { name: 'Загруженная модель' });
    expect(await within(model).findByText('qwen3.5-2b-q4')).toBeInTheDocument();
    // Router stats without EngineStats: no token rate is invented.
    const tps = screen.getByRole('group', { name: 'Токенов в секунду' });
    expect(await within(tps).findByText('GET /api/v1/stats')).toBeInTheDocument();
    expect(tps).toHaveTextContent('—');
    // CPU needs two samples: one poll is not enough to compute it.
    expect(screen.getByRole('group', { name: 'CPU демона' })).toHaveTextContent('—');
  });
});

describe('Playground', () => {
  it('is unavailable without chat endpoints', () => {
    connectMock({ '/api/v1/models': { models: [] } }, fx.readyNoEngine);
    const { container } = render(
      <TooltipProvider>
        <ConfirmProvider>
          <PlaygroundView />
        </ConfirmProvider>
      </TooltipProvider>,
    );
    expect(container.querySelector('[data-unavailable]')).toHaveTextContent('/v1/chat/completions');
  });
});

describe('App shell', () => {
  it('shows the connection panel instead of a section when offline', () => {
    useUi.setState({ section: 'models' });
    useConnection.setState({
      mode: 'browser',
      phase: 'offline',
      client: null,
      error: 'Демон не отвечает по адресу http://127.0.0.1:8690.',
    });
    render(<App />);
    expect(screen.getByText('Нет связи с демоном')).toBeInTheDocument();
    expect(
      screen.getByText(/Демон не отвечает по адресу http:\/\/127\.0\.0\.1:8690\./),
    ).toBeInTheDocument();
    expect(screen.queryByText('Моделей нет')).not.toBeInTheDocument();
  });

  it('keeps Settings usable offline', async () => {
    useUi.setState({ section: 'settings' });
    useConnection.setState({ mode: 'browser', phase: 'offline', client: null, error: 'x' });
    render(<App />);
    expect((await screen.findAllByText(/Тема/)).length).toBeGreaterThan(0);
  });
});
