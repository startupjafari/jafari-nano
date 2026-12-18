import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import type { Agent, McpInfo, Run, RunEvent, RunSummary, Tool } from '../../api/agents';
import { stopConnectionPolling, useConnection } from '../../daemon/store';
import { KIT_MESSAGES, setLocale } from '../../shared/lib/i18n';
import { ConfirmProvider } from '../../shared/ui/confirm-dialog';
import { Toaster } from '../../shared/ui/sonner';
import { TooltipProvider } from '../../shared/ui/tooltip';
import * as fx from '../../test/fixtures';
import { safetensorsModel } from '../../test/fixtures-library';
import { connectMock, jsonResponse, pending, wireError, type Route } from '../../test/mock-api';
import { AgentsView } from './AgentsView';
import { buildAgentBody, emptyForm } from './form';
import { buildTranscript, conversationOf, stepText } from './transcript';

// ---------------------------------------------------------------- fixtures

const helper: Agent = {
  id: 'helper',
  name: 'Model helper',
  description: 'Answers questions about the registered models',
  model: null,
  system_prompt: 'You help with models.',
  tools: ['list_models', 'model_info'],
  max_steps: 6,
  temperature: 0.2,
  preset: true,
  created_at: 1_765_000_000,
  updated_at: 1_765_000_000,
};

const writer: Agent = {
  ...helper,
  id: 'writer',
  name: 'Writer',
  description: '',
  model: 'qwen3.5-2b-q4',
  tools: [],
  max_steps: 2,
  temperature: 0.9,
  preset: false,
};

const tool = (over: Partial<Tool> & { name: string }): Tool => ({
  title: over.name,
  description: `${over.name} description`,
  input_schema: { type: 'object' },
  admin_only: false,
  read_only: true,
  mcp_only: false,
  available: true,
  ...over,
});

const tools: Tool[] = [
  tool({ name: 'list_models', title: 'List models' }),
  tool({ name: 'model_info', title: 'Model info' }),
  tool({ name: 'load_model', title: 'Load model', admin_only: true, read_only: false }),
  tool({ name: 'knowledge_search', title: 'Knowledge search', available: false }),
  tool({ name: 'mcp_ping', title: 'MCP ping', mcp_only: true }),
];

const runEvents: RunEvent[] = [
  { type: 'run', run: { id: 'run-1', agent_id: 'helper', model: 'qwen3.5-2b-q4', started_at: 5 } },
  { type: 'step', step: 1 },
  { type: 'delta', step: 1, text: 'Let me look.' },
  { type: 'tool_call', step: 1, id: 'c1', name: 'list_models', arguments: { limit: 5 } },
  {
    type: 'tool_result',
    step: 1,
    id: 'c1',
    name: 'list_models',
    ok: true,
    result: { models: ['qwen3.5-2b-q4'] },
    error: null,
    ms: 42,
  },
  { type: 'step', step: 2 },
  { type: 'delta', step: 2, text: 'There is one model: qwen3.5-2b-q4.' },
  { type: 'final', content: 'There is one model: qwen3.5-2b-q4.', steps: 2, finish_reason: 'stop' },
];

const summary: RunSummary = {
  id: 'run-old',
  agent_id: 'helper',
  model: 'qwen3.5-2b-q4',
  status: 'failed',
  input: 'Load the biggest model',
  started_at: 1_765_000_100,
  finished_at: 1_765_000_110,
  steps: 1,
};

const savedRun: Run = {
  ...summary,
  output: null,
  error: { code: 'permission_denied', message: 'load_model needs an admin key' },
  events: [
    {
      type: 'run',
      run: { id: 'run-old', agent_id: 'helper', model: 'qwen3.5-2b-q4', started_at: 1 },
    },
    { type: 'step', step: 1 },
    { type: 'tool_call', step: 1, id: 'c9', name: 'load_model', arguments: { id: 'big' } },
    {
      type: 'tool_result',
      step: 1,
      id: 'c9',
      name: 'load_model',
      ok: false,
      result: null,
      error: 'admin key required',
      ms: 3,
    },
    {
      type: 'error',
      error: { code: 'permission_denied', message: 'load_model needs an admin key' },
    },
  ],
};

const mcp: McpInfo = {
  enabled: true,
  protocol_version: '2025-06-18',
  server_name: 'jafari-nano',
  server_version: '0.1.0',
  http_url: 'http://127.0.0.1:8690/mcp',
  stdio: { command: '/usr/local/bin/jafari-nano', args: ['mcp'] },
  auth_required: true,
  tools: [
    {
      name: 'list_models',
      title: 'List models',
      description: 'Registered models',
      admin_only: false,
    },
    { name: 'load_model', title: 'Load model', description: 'Load into memory', admin_only: true },
  ],
  resources: ['nano://models/{id}'],
};

// ---------------------------------------------------------------- helpers

const json = (init: RequestInit) => JSON.parse(String(init.body)) as Record<string, unknown>;

function sse(events: unknown[], done = true) {
  const text =
    events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join('') + (done ? 'data: [DONE]\n\n' : '');
  const bytes = new TextEncoder().encode(text);
  return new Response(
    new ReadableStream<Uint8Array>({
      start(ctl) {
        ctl.enqueue(bytes);
        if (done) ctl.close();
      },
    }),
    { status: 200, headers: { 'content-type': 'text/event-stream', 'X-Nano-Run-Id': 'run-1' } },
  );
}

interface Calls {
  created: Record<string, unknown>[];
  updated: Record<string, unknown>[];
  deleted: string[];
  runs: Record<string, unknown>[];
  cancelled: string[];
  listed: number;
}

function connect(over: Record<string, Route | unknown> = {}, agents: Agent[] = [helper, writer]) {
  const calls: Calls = {
    created: [],
    updated: [],
    deleted: [],
    runs: [],
    cancelled: [],
    listed: 0,
  };
  connectMock(
    {
      '/api/v1/agents': ((_u, init) => {
        if (init.method === 'POST') {
          const b = json(init);
          calls.created.push(b);
          return jsonResponse({ ...helper, ...b, id: b.id ?? 'gen-1', preset: false }, 201);
        }
        calls.listed++;
        return jsonResponse({ agents });
      }) as Route,
      '/api/v1/agents/helper': ((_u, init) => {
        if (init.method === 'PUT') {
          calls.updated.push(json(init));
          return jsonResponse({ ...helper, ...json(init) });
        }
        if (init.method === 'DELETE') {
          calls.deleted.push('helper');
          return jsonResponse({ deleted: 'helper' });
        }
        return jsonResponse(helper);
      }) as Route,
      '/api/v1/agents/helper/runs': ((_u, init) => {
        if (init.method === 'POST') {
          calls.runs.push(json(init));
          return sse(runEvents);
        }
        return jsonResponse({ runs: [summary] });
      }) as Route,
      '/api/v1/agents/helper/runs/run-old': savedRun,
      '/api/v1/agents/helper/runs/run-1/cancel': (() => {
        calls.cancelled.push('run-1');
        return jsonResponse({ cancelled: true });
      }) as Route,
      '/api/v1/tools': { tools },
      '/api/v1/models': { models: [...fx.models, safetensorsModel] },
      '/api/v1/mcp': mcp,
      ...over,
    },
    fx.readyFull,
  );
  return calls;
}

/** `toaster: false` for the language walks: sonner keeps earlier tests' toasts in its store. */
function renderView(toaster = true) {
  return render(
    <ConfirmProvider>
      <TooltipProvider>
        <AgentsView />
        {toaster && <Toaster />}
      </TooltipProvider>
    </ConfirmProvider>,
  );
}

function choose(label: string | RegExp, option: string | RegExp) {
  const trigger = screen.getByRole('combobox', { name: label });
  fireEvent.pointerDown(trigger, { button: 0, ctrlKey: false, pointerType: 'mouse' });
  fireEvent.click(screen.getByRole('option', { name: option }));
}

/** The page sections (SegmentedTabs: toggle buttons, not ARIA tabs). */
const tabButtons = () => [
  ...document.querySelectorAll<HTMLElement>('[data-page] button[aria-pressed]'),
];

const card = (id: string) => document.querySelector(`[data-agent="${id}"]`) as HTMLElement;

async function openRun(id = 'helper') {
  await screen.findByText('Model helper');
  fireEvent.click(within(card(id)).getByRole('button', { name: 'Запустить' }));
  await screen.findByRole('textbox', { name: 'Задача для агента' });
}

function task(text: string) {
  const box = screen.getByRole('textbox', { name: 'Задача для агента' });
  fireEvent.change(box, { target: { value: text } });
  fireEvent.keyDown(box, { key: 'Enter' });
}

beforeEach(() => {
  setLocale('ru');
});

afterEach(() => {
  stopConnectionPolling();
  useConnection.setState({ client: null, phase: 'init' });
  vi.restoreAllMocks();
});

// ---------------------------------------------------------------- pure logic

describe('agent form (pure)', () => {
  it('validates the API limits per field', () => {
    const { body, errors } = buildAgentBody(
      {
        ...emptyForm(),
        id: 'Bad Id',
        name: '  ',
        description: 'x'.repeat(501),
        systemPrompt: 'y'.repeat(8001),
        maxSteps: '17',
        temperature: '2.5',
      },
      true,
    );
    expect(body).toBeNull();
    expect(errors).toEqual({
      id: { key: 'err.id' },
      name: { key: 'err.name' },
      description: { key: 'err.tooLong', vars: { max: 500 } },
      systemPrompt: { key: 'err.tooLong', vars: { max: 8000 } },
      maxSteps: { key: 'err.int', vars: { min: 1, max: 16 } },
      temperature: { key: 'err.range', vars: { min: 0, max: 2 } },
    });
    expect(
      buildAgentBody({ ...emptyForm(), name: 'a', maxSteps: '1.5' }, true).errors.maxSteps,
    ).toBeDefined();
  });

  it('builds the body; id only when creating and given; comma decimals accepted', () => {
    const form = {
      ...emptyForm(),
      name: ' Helper ',
      model: 'qwen',
      tools: ['a'],
      temperature: '0,7',
    };
    expect(buildAgentBody(form, true).body).toEqual({
      name: 'Helper',
      description: '',
      model: 'qwen',
      system_prompt: '',
      tools: ['a'],
      max_steps: 6,
      temperature: 0.7,
    });
    expect(buildAgentBody({ ...form, id: 'my-agent_1' }, true).body).toMatchObject({
      id: 'my-agent_1',
    });
    expect(buildAgentBody({ ...form, id: 'my-agent_1' }, false).body).not.toHaveProperty('id');
  });
});

describe('transcript (pure)', () => {
  it('folds events into steps, pairs tool results with calls, de-duplicates the final text', () => {
    const tr = buildTranscript(runEvents);
    expect(tr.runId).toBe('run-1');
    expect(tr.steps.map((s) => s.step)).toEqual([1, 2]);
    expect(tr.steps[0]!.text).toBe('Let me look.');
    expect(tr.steps[0]!.tools[0]).toMatchObject({
      id: 'c1',
      arguments: { limit: 5 },
      result: { ok: true, ms: 42 },
    });
    expect(stepText(tr, tr.steps[1]!)).toBe('');
    expect(stepText(tr, tr.steps[0]!)).toBe('Let me look.');
    expect(tr.final?.finishReason).toBe('stop');
  });

  it('a result without its call still shows; conversation takes finished turns only', () => {
    const tr = buildTranscript([
      {
        type: 'tool_result',
        step: 3,
        id: 'x',
        name: 'n',
        ok: false,
        result: null,
        error: 'e',
        ms: 1,
      },
    ]);
    expect(tr.steps[0]!.tools[0]).toMatchObject({ id: 'x', arguments: undefined });
    expect(
      conversationOf([
        { input: 'one', transcript: buildTranscript(runEvents) },
        { input: 'two', transcript: buildTranscript([{ type: 'cancelled' }]) },
      ]),
    ).toEqual([
      { role: 'user', content: 'one' },
      { role: 'assistant', content: 'There is one model: qwen3.5-2b-q4.' },
    ]);
  });
});

// ---------------------------------------------------------------- screen

describe('Agents screen', () => {
  it('lists agents as cards: preset, model or auto, tool chips, steps', async () => {
    connect();
    renderView();
    await screen.findByText('Model helper');
    const h = card('helper');
    expect(within(h).getByText('Пресет')).toBeInTheDocument();
    expect(within(h).getByText('Автовыбор модели')).toBeInTheDocument();
    expect(within(h).getByText('2 инструмента')).toBeInTheDocument();
    expect(within(h).getByText('list_models')).toBeInTheDocument();
    expect(within(h).getByText('До 6 шагов')).toBeInTheDocument();
    const w = card('writer');
    expect(within(w).getByText('qwen3.5-2b-q4')).toBeInTheDocument();
    expect(within(w).getByText('Без инструментов')).toBeInTheDocument();
    expect(within(w).getByText('Без описания')).toBeInTheDocument();
    expect(within(w).queryByText('Пресет')).toBeNull();
  });

  it('empty and error states', async () => {
    connect({}, []);
    const first = renderView();
    expect(await screen.findByText('Агентов пока нет')).toBeInTheDocument();
    first.unmount();
    connect({ '/api/v1/agents': (() => wireError('internal', 'store broken', 500)) as Route });
    renderView();
    expect(await screen.findByText('store broken')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Повторить' })).toBeInTheDocument();
  });

  it('shows a skeleton while loading', () => {
    connect({ '/api/v1/agents': pending });
    renderView();
    expect(screen.getAllByRole('status').length).toBeGreaterThan(0);
  });

  it('create: chat models only, MCP-only tools hidden, unavailable disabled, inline errors', async () => {
    const calls = connect();
    renderView();
    await screen.findByText('Model helper');
    fireEvent.click(screen.getByRole('button', { name: 'Создать агента' }));
    const dialog = await screen.findByRole('dialog', { name: 'Новый агент' });
    await within(dialog).findByText('Список моделей');
    // A built-in tool is localized; a tool unknown to the Desktop keeps the API title.
    expect(within(dialog).getByText('Зарегистрированные модели сервера')).toBeInTheDocument();
    expect(within(dialog).getByText('Load model')).toBeInTheDocument();
    // Tools: MCP-only excluded; admin badge; unavailable → disabled with the hint.
    expect(within(dialog).queryByText('MCP ping')).toBeNull();
    const load = dialog.querySelector('[data-tool="load_model"]') as HTMLElement;
    expect(within(load).getByText('только админ')).toBeInTheDocument();
    const ks = dialog.querySelector('[data-tool="knowledge_search"]') as HTMLElement;
    expect(within(ks).getByRole('checkbox')).toBeDisabled();
    expect(within(ks).getByText('Недоступен на этом сервере')).toBeInTheDocument();
    // Model picker: auto + chat models only.
    const trigger = within(dialog).getByRole('combobox', { name: 'Модель' });
    fireEvent.pointerDown(trigger, { button: 0, ctrlKey: false, pointerType: 'mouse' });
    const options = screen.getAllByRole('option').map((o) => o.textContent);
    expect(options).toEqual(['Автовыбор при запуске', 'qwen3.5-2b-q4']);
    fireEvent.click(screen.getByRole('option', { name: 'qwen3.5-2b-q4' }));

    // Invalid → inline errors, no request.
    fireEvent.change(within(dialog).getByLabelText('Максимум шагов'), { target: { value: '40' } });
    fireEvent.click(within(dialog).getByRole('button', { name: 'Создать' }));
    expect(await within(dialog).findByText('Укажите название')).toBeInTheDocument();
    expect(within(dialog).getByText('Целое число от 1 до 16')).toBeInTheDocument();
    expect(calls.created).toHaveLength(0);

    fireEvent.change(within(dialog).getByLabelText('Название'), { target: { value: 'Ops' } });
    fireEvent.change(within(dialog).getByLabelText('Максимум шагов'), { target: { value: '8' } });
    fireEvent.click(within(dialog).getByRole('checkbox', { name: 'Список моделей' }));
    fireEvent.click(within(dialog).getByRole('checkbox', { name: 'Load model' }));
    const listedBefore = calls.listed;
    fireEvent.click(within(dialog).getByRole('button', { name: 'Создать' }));
    await waitFor(() => expect(calls.created).toHaveLength(1));
    expect(calls.created[0]).toEqual({
      name: 'Ops',
      description: '',
      model: 'qwen3.5-2b-q4',
      system_prompt: '',
      tools: ['list_models', 'load_model'],
      max_steps: 8,
      temperature: 0.2,
    });
    expect(await screen.findByText('Агент «Ops» создан')).toBeInTheDocument();
    await waitFor(() => expect(calls.listed).toBeGreaterThan(listedBefore));
    expect(screen.queryByRole('dialog', { name: 'Новый агент' })).toBeNull();
  });

  it('edit sends a PUT to the agent route', async () => {
    const updated: Record<string, unknown>[] = [];
    connect({
      '/api/v1/agents/writer': ((_u, init) => {
        updated.push(json(init));
        return jsonResponse({ ...writer, ...json(init) });
      }) as Route,
    });
    renderView();
    await screen.findByText('Writer');
    fireEvent.click(within(card('writer')).getByRole('button', { name: 'Изменить' }));
    const dialog = await screen.findByRole('dialog', { name: 'Агент «Writer»' });
    await within(dialog).findByRole('combobox', { name: 'Модель' });
    choose('Модель', 'Автовыбор при запуске');
    fireEvent.change(within(dialog).getByLabelText('Температура'), { target: { value: '1.5' } });
    fireEvent.click(within(dialog).getByRole('button', { name: 'Сохранить' }));
    await waitFor(() => expect(updated).toHaveLength(1));
    expect(updated[0]).toEqual({
      name: 'Writer',
      description: '',
      model: null,
      system_prompt: 'You help with models.',
      tools: [],
      max_steps: 2,
      temperature: 1.5,
    });
    expect(await screen.findByText('Агент «Writer» сохранён')).toBeInTheDocument();
  });

  it('a non-admin key: 403 on create is a toast with the reason, the dialog stays', async () => {
    connect({
      '/api/v1/agents': ((_u, init) =>
        init.method === 'POST'
          ? wireError('permission_denied', 'admin key required', 403)
          : jsonResponse({ agents: [helper] })) as Route,
    });
    renderView();
    await screen.findByText('Model helper');
    fireEvent.click(screen.getByRole('button', { name: 'Создать агента' }));
    const dialog = await screen.findByRole('dialog', { name: 'Новый агент' });
    fireEvent.change(within(dialog).getByLabelText('Название'), { target: { value: 'X' } });
    fireEvent.click(within(dialog).getByRole('button', { name: 'Создать' }));
    expect(await screen.findByText(/admin key required/)).toBeInTheDocument();
    expect(screen.getByRole('dialog', { name: 'Новый агент' })).toBeInTheDocument();
  });

  it('delete asks for confirmation, then DELETEs', async () => {
    const calls = connect();
    renderView();
    await screen.findByText('Model helper');
    fireEvent.click(within(card('helper')).getByRole('button', { name: 'Удалить' }));
    const confirmDialog = await screen.findByRole('alertdialog');
    expect(confirmDialog).toHaveTextContent('Удалить агента «Model helper»?');
    fireEvent.click(within(confirmDialog).getByRole('button', { name: 'Удалить' }));
    await waitFor(() => expect(calls.deleted).toEqual(['helper']));
    expect(await screen.findByText('Агент «Model helper» удалён')).toBeInTheDocument();
  });

  it('run: streamed transcript with the tool call, result and final; the next task sends the conversation', async () => {
    const calls = connect();
    renderView();
    await openRun();
    task('How many models?');
    const final = await screen.findByText('There is one model: qwen3.5-2b-q4.');
    expect(final.closest('[data-final]')).toHaveAttribute('data-finish', 'stop');
    // The final text is shown once (not again as the step-2 text).
    expect(screen.getAllByText('There is one model: qwen3.5-2b-q4.')).toHaveLength(1);
    expect(screen.getByText('Let me look.')).toBeInTheDocument();
    const call = document.querySelector('[data-tool-call="list_models"]') as HTMLElement;
    expect(call).toHaveAttribute('data-status', 'ok');
    expect(within(call).getByText('Успешно')).toBeInTheDocument();
    expect(call.textContent).toContain('"limit": 5');
    expect(call.textContent).toContain('"qwen3.5-2b-q4"');
    expect(screen.getByText('Запуск run-1')).toBeInTheDocument();
    expect(calls.runs[0]).toEqual({ input: 'How many models?', stream: true });

    task('And its size?');
    await waitFor(() => expect(calls.runs).toHaveLength(2));
    expect(calls.runs[1]).toEqual({
      input: 'And its size?',
      stream: true,
      conversation: [
        { role: 'user', content: 'How many models?' },
        { role: 'assistant', content: 'There is one model: qwen3.5-2b-q4.' },
      ],
    });
    await waitFor(() =>
      expect(document.querySelectorAll('[data-turn][data-phase="done"]')).toHaveLength(2),
    );
  });

  it('stop aborts the stream and calls the cancel endpoint', async () => {
    const calls = connect({
      '/api/v1/agents/helper/runs': ((_u, init) =>
        init.method === 'POST'
          ? sse(runEvents.slice(0, 3), false)
          : jsonResponse({ runs: [] })) as Route,
    });
    renderView();
    await openRun();
    task('Long task');
    await screen.findByText('Let me look.');
    fireEvent.click(screen.getByRole('button', { name: 'Остановить' }));
    await waitFor(() => expect(calls.cancelled).toEqual(['run-1']));
    expect(await screen.findByText('Запуск остановлен')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Запустить' })).toBeInTheDocument();
  });

  it('an error event and a refused request are shown as error alerts', async () => {
    connect({
      '/api/v1/agents/helper/runs': ((_u, init) =>
        init.method === 'POST'
          ? sse([
              runEvents[0],
              { type: 'error', error: { code: 'not_ready', message: 'no engine' } },
            ])
          : jsonResponse({ runs: [] })) as Route,
    });
    renderView();
    await openRun();
    task('Anything');
    const alert = await screen.findByText(/Запуск завершился ошибкой: no engine/);
    expect(alert.closest('[data-run-error]')).toHaveTextContent('Код: not_ready');
  });

  it('a request refused before the stream (404) is an error alert in the turn', async () => {
    connect({
      '/api/v1/agents/helper/runs': ((_u, init) =>
        init.method === 'POST'
          ? wireError('invalid_input', 'input is too long', 400)
          : jsonResponse({ runs: [] })) as Route,
    });
    renderView();
    await openRun();
    task('x');
    expect(await screen.findByText(/input is too long/)).toBeInTheDocument();
    expect(document.querySelector('[data-turn]')).toHaveAttribute('data-phase', 'failed');
  });

  it('recent runs: a saved run opens in the same transcript view', async () => {
    connect();
    renderView();
    await openRun();
    const row = await screen.findByRole('button', {
      name: 'Открыть запуск: Load the biggest model',
    });
    expect(row).toHaveTextContent('ошибка');
    fireEvent.click(row);
    const viewing = await screen.findByText('Сохранённый запуск');
    expect(viewing.closest('[data-viewing]')).toHaveAttribute('data-viewing', 'run-old');
    const call = document.querySelector('[data-tool-call="load_model"]') as HTMLElement;
    expect(call).toHaveAttribute('data-status', 'error');
    expect(within(call).getByText('admin key required')).toBeInTheDocument();
    expect(screen.getByText(/load_model needs an admin key/)).toBeInTheDocument();
    // The task box is hidden while a saved run is shown; «К диалогу» brings it back.
    expect(screen.queryByRole('textbox', { name: 'Задача для агента' })).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: 'К диалогу' }));
    expect(screen.getByRole('textbox', { name: 'Задача для агента' })).toBeInTheDocument();
  });

  it('MCP tab: status, auth note, snippets with the placeholder only, admin badges, copy', async () => {
    connect();
    const writeText = vi.fn(() => Promise.resolve());
    Object.defineProperty(navigator, 'clipboard', { value: { writeText }, configurable: true });
    renderView();
    await screen.findByText('Model helper');
    fireEvent.click(tabButtons()[1]!);
    await screen.findByText('MCP-сервер');
    expect(screen.getByText('http://127.0.0.1:8690/mcp')).toBeInTheDocument();
    expect(screen.getByText('/usr/local/bin/jafari-nano mcp')).toBeInTheDocument();
    expect(screen.getByText('Сервер требует API-ключ')).toBeInTheDocument();
    const desktop = document.querySelector('[data-snippet="claude-desktop"]') as HTMLElement;
    expect(desktop.textContent).toContain('"JAFARI_NANO_API_KEY": "<API_KEY>"');
    const code = document.querySelector('[data-snippet="claude-code"]') as HTMLElement;
    expect(code.textContent).toContain(
      'claude mcp add --transport http jafari-nano http://127.0.0.1:8690/mcp --header "Authorization: Bearer <API_KEY>"',
    );
    const tools = document.querySelector('[data-mcp-tools]') as HTMLElement;
    expect(
      within(tools.querySelector('[data-mcp-tool="load_model"]') as HTMLElement).getByText(
        'только админ',
      ),
    ).toBeInTheDocument();
    expect(screen.getByText('nano://models/{id}')).toBeInTheDocument();
    await act(async () => {
      fireEvent.click(
        within(document.querySelector('[data-snippet="cursor"]') as HTMLElement).getByRole(
          'button',
          { name: /Копировать/ },
        ),
      );
    });
    expect(writeText).toHaveBeenCalledWith(
      expect.stringContaining('"url": "http://127.0.0.1:8690/mcp"'),
    );
  });

  it('MCP tab without auth: no placeholder anywhere', async () => {
    connect({ '/api/v1/mcp': { ...mcp, auth_required: false, enabled: false } });
    renderView();
    await screen.findByText('Model helper');
    fireEvent.click(tabButtons()[1]!);
    await screen.findByText('MCP-сервер');
    expect(document.querySelector('[data-mcp-disabled]')).not.toBeNull();
    expect(document.querySelector('[data-mcp]')!.textContent).not.toContain('<API_KEY>');
  });
});

// ---------------------------------------------------------------- languages

const CYRILLIC = /[А-Яа-яЁё]/;
const WORD = /[А-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі]{4,}/g;
const dictionaries = import.meta.glob<Record<string, unknown>>('../../**/messages.ts', {
  eager: true,
});
const KK_WORDS = new Set(
  [...Object.values(KIT_MESSAGES), ...Object.values(dictionaries).flatMap((m) => Object.values(m))]
    .flatMap((m) => Object.values((m as { kk?: Record<string, string> }).kk ?? {}))
    .flatMap((s) => s.match(WORD) ?? []),
);

function visibleText(): string {
  const nodes: string[] = [];
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let n = walker.nextNode(); n; n = walker.nextNode()) nodes.push(n.textContent ?? '');
  const attrs = [...document.body.querySelectorAll('*')].flatMap((el) =>
    ['aria-label', 'placeholder', 'title'].map((a) => el.getAttribute(a) ?? ''),
  );
  return [...nodes, ...attrs].join('\n');
}

/** Every surface of the screen: list, the create dialog, a run with its history, MCP. */
async function walkScreens(): Promise<string> {
  let text = '';
  const tabs = tabButtons();
  await waitFor(() => expect(document.querySelector('[data-agent="helper"]')).not.toBeNull());
  text += visibleText();
  fireEvent.click(
    screen.getByRole('button', { name: /^(Create agent|Агент құру|Создать агента)$/ }),
  );
  await waitFor(() => expect(document.querySelector('[data-tool="list_models"]')).not.toBeNull());
  text += visibleText();
  fireEvent.keyDown(document.activeElement ?? document.body, { key: 'Escape' });
  await waitFor(() => expect(document.querySelector('[data-agent-form]')).toBeNull());
  fireEvent.click(tabs[1]!);
  await waitFor(() => expect(document.querySelector('[data-mcp]')).not.toBeNull());
  text += visibleText();
  fireEvent.click(tabButtons()[0]!);
  await waitFor(() => expect(document.querySelector('[data-agent="helper"]')).not.toBeNull());
  const runButton = card('helper').querySelector('[data-slot="button"]') as HTMLElement;
  fireEvent.click(runButton);
  const box = await waitFor(() => {
    const el = document.querySelector('[data-run-panel] textarea');
    expect(el).not.toBeNull();
    return el as HTMLTextAreaElement;
  });
  await waitFor(() => expect(document.querySelector('[data-run="run-old"]')).not.toBeNull());
  fireEvent.change(box, { target: { value: 'Task' } });
  fireEvent.keyDown(box, { key: 'Enter' });
  await waitFor(() => expect(document.querySelector('[data-final]')).not.toBeNull());
  text += visibleText();
  fireEvent.click(document.querySelector('[data-run="run-old"]') as HTMLElement);
  await waitFor(() => expect(document.querySelector('[data-viewing]')).not.toBeNull());
  text += visibleText();
  return text;
}

describe('Agents in other languages', () => {
  it('English has no Cyrillic', async () => {
    setLocale('en');
    connect();
    renderView(false);
    const text = await walkScreens();
    const bad = text.split('\n').filter((l) => CYRILLIC.test(l));
    expect(bad).toEqual([]);
  });

  it('Kazakh has no Russian words left', async () => {
    connect();
    const ru = renderView(false);
    const russian = new Set((await walkScreens()).match(WORD) ?? []);
    ru.unmount();
    setLocale('kk');
    connect();
    renderView(false);
    const kk = (await walkScreens()).match(WORD) ?? [];
    const leftovers = [...new Set(kk)].filter((w) => russian.has(w) && !KK_WORDS.has(w));
    expect(leftovers).toEqual([]);
  });
});
