import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';

import type { DigestProgress, DigestResult, Job } from '../api/types';
import { stopConnectionPolling, useConnection } from '../daemon/store';
import { KnowledgeView } from '../features/knowledge/KnowledgeView';
import { setLocale } from '../shared/lib/i18n';
import { ConfirmProvider } from '../shared/ui/confirm-dialog';
import { TooltipProvider } from '../shared/ui/tooltip';
import * as fx from '../test/fixtures';
import { connectMock, jsonResponse } from '../test/mock-api';
import { DigestDialog, DigestStatus } from './DocumentDigest';

afterEach(() => {
  stopConnectionPolling();
  useConnection.setState({ phase: 'init', client: null, ready: null, health: null, error: null });
  setLocale('ru');
});

const progress = (p: Partial<DigestProgress>): DigestProgress => ({
  phase: 'map',
  done: 1,
  total: 6,
  parts: 4,
  level: 0,
  elapsed_ms: 20_000,
  eta_ms: 95_000,
  tokens_in: 3000,
  tokens_out: 200,
  model: 'qwen3.5-0.8b',
  ...p,
});

const result: DigestResult = {
  text: 'Итог: <img src=x onerror="alert(1)"> капитан пересчитал бочки.',
  parts: 4,
  calls: 6,
  levels: 1,
  tokens_in: 9000,
  tokens_out: 700,
  elapsed_ms: 130_000,
  model: 'qwen3.5-0.8b',
  mode: 'fast',
  truncated_calls: 2,
  answer_truncated: true,
  cut_parts: 0,
};

const job = (over: Partial<Job>): Job => ({
  id: 'job-d1',
  kind: 'knowledge_digest',
  state: 'running',
  progress: 1 / 6,
  message: null,
  created_at: 1,
  started_at: 1,
  finished_at: null,
  cancel_requested: false,
  result: null,
  error: null,
  ...over,
});

describe('DigestStatus', () => {
  it('shows the part being read, the calls and the time left', () => {
    render(<DigestStatus job={job({ details: progress({}) })} onCancel={() => {}} />);
    expect(screen.getByText('Чтение части 2 из 4')).toBeInTheDocument();
    expect(screen.getByText(/Вызов модели 1 из 6 · Осталось ≈ 1 мин 35 с/)).toBeInTheDocument();
    expect(screen.getByRole('progressbar')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Отменить' })).toBeEnabled();
  });

  it('renders the result as plain text, never as HTML', () => {
    const { container } = render(
      <DigestStatus
        job={job({ state: 'succeeded', result, details: progress({ phase: 'done', done: 6 }) })}
      />,
    );
    const text = screen.getByTestId('digest-text');
    expect(text.textContent).toBe(result.text);
    expect(container.querySelector('img')).toBeNull();
    expect(screen.getByText(/4 части · 6 вызовов модели/)).toBeInTheDocument();
    expect(screen.getByText(/лимит длины: 1/)).toBeInTheDocument();
    expect(screen.getByText(/последнему законченному предложению/)).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Отменить' })).toBeNull();
  });

  it('says when stopping restarted the runtime, and shows failures', () => {
    const cancelled = progress({
      phase: 'cancelled',
      cancel: { at: 'prefill', runtime_restarted: true, stop_ms: 900 },
    });
    const { rerender } = render(
      <DigestStatus job={job({ state: 'cancelled', details: cancelled })} />,
    );
    expect(screen.getByText(/среда выполнения модели перезапущена/)).toBeInTheDocument();
    rerender(
      <DigestStatus
        job={job({
          state: 'failed',
          error: {
            code: 'resource_exhausted',
            message: 'too many parts',
            retryable: false,
            type: 'error',
          },
        })}
      />,
    );
    expect(screen.getByText('too many parts')).toBeInTheDocument();
    expect(screen.getByText('(resource_exhausted)')).toBeInTheDocument();
  });

  it('is translated', () => {
    setLocale('kk');
    render(<DigestStatus job={job({ details: progress({ phase: 'final' }) })} />);
    expect(screen.getByText('Жауап жазылуда')).toBeInTheDocument();
  });
});

describe('DigestDialog', () => {
  it('starts the digest with the instruction, mode and interface language, then shows the answer', async () => {
    const posts: unknown[] = [];
    let polls = 0;
    connectMock(
      {
        '/api/v1/knowledge/documents/doc%201/digest': (_u: URL, init: RequestInit) => {
          posts.push(JSON.parse(String(init.body)));
          return jsonResponse(job({ state: 'queued', progress: null }), 202);
        },
        '/api/v1/jobs/job-d1': () => {
          polls += 1;
          return jsonResponse(
            polls === 1
              ? job({ details: progress({}) })
              : job({ state: 'succeeded', result, details: progress({ phase: 'done', done: 6 }) }),
          );
        },
      },
      { ...fx.readyFull, capabilities: { ...fx.readyFull.capabilities, knowledge_digest: true } },
    );
    render(
      <TooltipProvider>
        <DigestDialog documentId="doc 1" source="voyage.txt" onClose={() => {}} />
      </TooltipProvider>,
    );
    const dialog = screen.getByRole('dialog');
    expect(within(dialog).getByText('Прочитать целиком: voyage.txt')).toBeInTheDocument();
    fireEvent.change(within(dialog).getByLabelText('Что сделать с документом'), {
      target: { value: '  Сколько бочек?  ' },
    });
    fireEvent.click(within(dialog).getByRole('button', { name: 'Качественно' }));
    fireEvent.click(within(dialog).getByRole('button', { name: 'Читать' }));
    expect(
      await within(dialog).findByTestId('digest-text', {}, { timeout: 4000 }),
    ).toHaveTextContent('капитан пересчитал бочки');
    expect(posts).toEqual([{ instruction: 'Сколько бочек?', mode: 'standard', lang: 'ru' }]);
    expect(within(dialog).getByRole('button', { name: 'Ещё раз' })).toBeEnabled();
  });
});

describe('Knowledge screen: read in full', () => {
  const renderView = () =>
    render(
      <ConfirmProvider>
        <TooltipProvider>
          <KnowledgeView />
        </TooltipProvider>
      </ConfirmProvider>,
    );

  it('offers the action only when the daemon can read documents', async () => {
    connectMock({ '/api/v1/knowledge': fx.knowledge }, fx.readyFull);
    const { unmount } = renderView();
    await screen.findByText('architecture.md');
    expect(screen.queryByRole('button', { name: /Прочитать целиком/ })).toBeNull();
    unmount();

    connectMock(
      { '/api/v1/knowledge': fx.knowledge },
      { ...fx.readyFull, capabilities: { ...fx.readyFull.capabilities, knowledge_digest: true } },
    );
    renderView();
    await screen.findByText('architecture.md');
    fireEvent.click(screen.getByRole('button', { name: 'Прочитать целиком: architecture.md' }));
    await waitFor(() =>
      expect(screen.getByRole('dialog')).toHaveTextContent('Прочитать целиком: architecture.md'),
    );
  });
});
