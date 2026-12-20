import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';

import type { ChatRequest, Job, ModelStatus } from '../../api/types';
import { stopConnectionPolling, useConnection } from '../../daemon/store';
import { ConfirmProvider } from '../../shared/ui/confirm-dialog';
import { TooltipProvider } from '../../shared/ui/tooltip';
import * as fx from '../../test/fixtures';
import { connectMock, jsonResponse, wireError, type Route } from '../../test/mock-api';
import { PlaygroundView } from './PlaygroundView';
import {
  PASTE_AS_FILE_CHARS,
  attachmentIds,
  modelHasVision,
  userContent,
  visionAvailable,
  type AttachmentInfo,
} from './attachments';
import { usePlayground } from './store';

const NOW = Math.floor(Date.now() / 1000);

function info(p: Partial<AttachmentInfo> = {}): AttachmentInfo {
  return {
    id: 'doc_small',
    name: 'notes.txt',
    bytes: 1200,
    tokens: 310,
    kind: 'inline',
    expires_at: NOW + 86_400,
    doc_type: 'text',
    chunks: 1,
    text_bytes: 1200,
    mode: 'standard',
    inline_limit: 2572,
    duplicate: false,
    ...p,
  };
}

function sse(text: string): Response {
  const chunk = (delta: object, finish: string | null) =>
    `data: ${JSON.stringify({
      id: 'c',
      object: 'chat.completion.chunk',
      created: 0,
      model: 'qwen',
      choices: [{ index: 0, delta, finish_reason: finish }],
    })}\n\n`;
  return new Response(chunk({ content: text }, null) + chunk({}, 'stop') + 'data: [DONE]\n\n', {
    status: 200,
    headers: { 'content-type': 'text/event-stream' },
  });
}

interface Daemon {
  routes: Record<string, unknown>;
  chats: ChatRequest[];
  uploads: { name: string | null; mode: string | null; body: unknown }[];
  deleted: string[];
}

/** A mock daemon with the attachment routes; `upload` answers each upload in turn. */
function connect(opts: {
  upload?: (name: string) => Response;
  chat?: () => Response;
  models?: ModelStatus[];
  openapiPaths?: Record<string, unknown>;
}): Daemon {
  const d: Daemon = { routes: {}, chats: [], uploads: [], deleted: [] };
  const upload: Route = (url, init) => {
    if (init.method === 'DELETE') return wireError('method_not_allowed', 'no', 405);
    const name = url.searchParams.get('name');
    d.uploads.push({ name, mode: url.searchParams.get('mode'), body: init.body });
    return opts.upload ? opts.upload(name ?? '') : jsonResponse(info({ name: name ?? '' }), 201);
  };
  d.routes = {
    '/api/v1/models': { models: opts.models ?? fx.models },
    '/v1/chat/completions': (_u: URL, init: RequestInit) => {
      d.chats.push(JSON.parse(String(init.body)) as ChatRequest);
      return opts.chat ? opts.chat() : sse('Ответ по файлу.');
    },
    '/api/v1/chat/attachments': upload,
    '/openapi.json': { ...fx.openapi, paths: { ...fx.openapi.paths, ...opts.openapiPaths } },
  };
  // DELETE /api/v1/chat/attachments/{id}
  for (const id of ['doc_small', 'doc_big', 'doc_other']) {
    d.routes[`/api/v1/chat/attachments/${id}`] = (_u: URL, init: RequestInit) => {
      if (init.method !== 'DELETE') return wireError('not_found', 'no', 404);
      d.deleted.push(id);
      return jsonResponse({ id, name: 'x', deleted: true });
    };
  }
  connectMock(d.routes, fx.readyFull);
  return d;
}

function renderView() {
  return render(
    <TooltipProvider>
      <ConfirmProvider>
        <PlaygroundView />
      </ConfirmProvider>
    </TooltipProvider>,
  );
}

const fileInput = () => screen.getByTestId('attach-input') as HTMLInputElement;
const chips = () => document.querySelectorAll<HTMLElement>('[data-attachment]');

function pick(...files: File[]) {
  fireEvent.change(fileInput(), { target: { files } });
}

async function send(text: string) {
  fireEvent.change(screen.getByRole('textbox', { name: 'Сообщение' }), { target: { value: text } });
  await waitFor(() => expect(screen.getByRole('button', { name: 'Отправить' })).toBeEnabled());
  fireEvent.click(screen.getByRole('button', { name: 'Отправить' }));
}

const visionModel: ModelStatus = {
  ...fx.models[0]!,
  record: {
    ...fx.models[0]!.record,
    spec: { ...fx.models[0]!.record.spec, capabilities: ['chat', 'vision'] },
  },
};

beforeEach(() => {
  localStorage.clear();
  usePlayground.getState().clearAll();
});

afterEach(() => {
  stopConnectionPolling();
  useConnection.setState({ phase: 'init', client: null, ready: null, health: null, error: null });
});

describe('attachments: helpers', () => {
  it('detects vision in every capabilities shape; missing means no', () => {
    expect(modelHasVision(fx.models[0])).toBe(false);
    expect(modelHasVision(visionModel)).toBe(true);
    const objectShape = {
      ...fx.models[0]!,
      capabilities: { vision: true },
    } as unknown as ModelStatus;
    expect(modelHasVision(objectShape)).toBe(true);
    const falseShape = {
      ...fx.models[0]!,
      capabilities: { vision: false },
    } as unknown as ModelStatus;
    expect(modelHasVision(falseShape)).toBe(false);
    expect(modelHasVision(undefined)).toBe(false);
    expect(visionAvailable([visionModel], 'auto')).toBe(true);
    expect(visionAvailable(fx.models, 'auto')).toBe(false);
    expect(visionAvailable([visionModel], 'qwen3.5-2b-q4')).toBe(true);
    expect(visionAvailable([visionModel], null)).toBe(false);
  });

  it('carries live files of the dialog, new ones first, without repeats, at most 8', () => {
    const file = (id: string, expiresAt: number) => ({
      kind: 'file' as const,
      name: id,
      size: 1,
      id,
      expiresAt,
    });
    const image = { kind: 'image' as const, name: 'p.png', size: 1 };
    expect(
      attachmentIds(
        ['new'],
        [
          [file('old', NOW + 3600), image],
          undefined,
          [file('gone', NOW + 10), file('new', NOW + 3600)],
        ],
        NOW,
      ),
    ).toEqual(['new', 'old']);
    const many = Array.from({ length: 12 }, (_, i) => file(`d${i}`, NOW + 3600));
    expect(attachmentIds([], [many], NOW)).toHaveLength(8);
  });

  it('puts images after the text as image_url parts; text alone stays a string', () => {
    expect(userContent('q', [])).toBe('q');
    expect(userContent('q', ['data:image/png;base64,AA'])).toEqual([
      { type: 'text', text: 'q' },
      { type: 'image_url', image_url: { url: 'data:image/png;base64,AA' } },
    ]);
  });
});

describe('attachments: composer', () => {
  it('uploads a document, shows its size, tokens and fit, and sends its id with the question', async () => {
    const d = connect({});
    renderView();
    pick(new File(['Пароль от склада: 4471.'], 'notes.txt', { type: 'text/plain' }));

    await waitFor(() => expect(chips()[0]).toHaveAttribute('data-status', 'ready'));
    expect(d.uploads).toHaveLength(1);
    expect(d.uploads[0]).toMatchObject({ name: 'notes.txt', mode: 'standard' });
    expect(d.uploads[0]!.body).toBeInstanceOf(Blob);
    const chip = chips()[0]!;
    expect(chip).toHaveAttribute('data-fit', 'inline');
    expect(chip).toHaveTextContent('notes.txt');
    expect(chip).toHaveTextContent('≈ 310 ток.');
    expect(within(chip).getByText('целиком')).toBeInTheDocument();

    await send('Какой пароль от склада?');
    await waitFor(() => expect(d.chats).toHaveLength(1));
    expect(d.chats[0]!.nano).toMatchObject({ attachments: ['doc_small'], mode: 'standard' });
    expect(d.chats[0]!.messages.at(-1)).toEqual({
      role: 'user',
      content: 'Какой пароль от склада?',
    });
    // The composer is empty again; the chip moved to the sent message.
    await screen.findByText('Ответ по файлу.');
    const user = document.querySelector('[data-role="user"]')!;
    expect(within(user as HTMLElement).getByText('notes.txt')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Убрать «notes.txt»' })).toBeNull();
    const stored = usePlayground.getState().sessions[0]!.messages[0]!;
    expect(stored.attachments).toEqual([
      expect.objectContaining({ kind: 'file', id: 'doc_small', fit: 'inline', tokens: 310 }),
    ]);

    // The next question of the dialog still sends the file.
    expect(screen.getByText(/Файлы диалога тоже учитываются: notes.txt/)).toBeInTheDocument();
    await send('А что ещё там написано?');
    await waitFor(() => expect(d.chats).toHaveLength(2));
    expect(d.chats[1]!.nano).toMatchObject({ attachments: ['doc_small'] });
  });

  it('sends files without a question as a request for a summary', async () => {
    const d = connect({});
    renderView();
    pick(new File(['text'], 'notes.txt', { type: 'text/plain' }));
    await waitFor(() => expect(chips()[0]).toHaveAttribute('data-status', 'ready'));
    fireEvent.click(screen.getByRole('button', { name: 'Отправить' }));
    await waitFor(() => expect(d.chats).toHaveLength(1));
    expect(d.chats[0]!.messages.at(-1)).toMatchObject({
      content: 'Кратко перескажи содержимое прикреплённых файлов.',
    });
  });

  it('removing an uploaded file deletes it on the daemon', async () => {
    const d = connect({});
    renderView();
    pick(new File(['text'], 'notes.txt', { type: 'text/plain' }));
    await waitFor(() => expect(chips()[0]).toHaveAttribute('data-status', 'ready'));
    fireEvent.click(screen.getByRole('button', { name: 'Убрать «notes.txt»' }));
    expect(chips()).toHaveLength(0);
    await waitFor(() => expect(d.deleted).toEqual(['doc_small']));
    // Nothing left to send.
    expect(screen.getByRole('button', { name: 'Отправить' })).toBeDisabled();
  });

  it('marks a large file as fragments and blocks sending while uploading', async () => {
    let release!: () => void;
    const gate = new Promise<void>((r) => (release = r));
    const d = connect({
      upload: () =>
        jsonResponse(
          info({ id: 'doc_big', name: 'book.txt', tokens: 2_400_000, kind: 'indexed' }),
          201,
        ),
    });
    // The daemon answers only when the test lets it (bytes sent, extraction running).
    const original = d.routes['/api/v1/chat/attachments'] as Route;
    const held: Route = async (u, i) => {
      await gate;
      return original(u, i);
    };
    d.routes['/api/v1/chat/attachments'] = held;
    renderView();
    pick(new File(['x'.repeat(1000)], 'book.txt', { type: 'text/plain' }));
    fireEvent.change(screen.getByRole('textbox', { name: 'Сообщение' }), {
      target: { value: 'О чём книга?' },
    });
    expect(chips()[0]).toHaveAttribute('data-status', 'uploading');
    expect(screen.getByRole('button', { name: 'Отправить' })).toBeDisabled();
    await act(async () => release());
    await waitFor(() => expect(chips()[0]).toHaveAttribute('data-fit', 'indexed'));
    expect(within(chips()[0]!).getByText('фрагменты')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Отправить' })).toBeEnabled();
  });

  it('shows the daemon refusal on the chip (too large, unsupported format)', async () => {
    connect({
      upload: (name) =>
        name === 'big.pdf'
          ? wireError('payload_too_large', 'body exceeds 1048576 bytes', 413)
          : wireError('unsupported', 'unsupported document type', 501),
    });
    renderView();
    pick(
      new File(['%PDF'], 'big.pdf', { type: 'application/pdf' }),
      new File(['PK'], 'a.zip', { type: 'application/zip' }),
    );
    await waitFor(() => expect(chips()[1]).toHaveAttribute('data-status', 'error'));
    expect(chips()[0]).toHaveAttribute('data-status', 'error');
    expect(chips()[1]).toHaveTextContent(
      'Этот формат не поддерживается: прикрепляйте txt, md, html, docx, pdf или текст.',
    );
    expect(chips()[0]).toHaveTextContent('Не удалось прикрепить «big.pdf»');
  });

  it('turns a very long pasted text into a .txt attachment', async () => {
    const d = connect({});
    renderView();
    const long = 'строка текста\n'.repeat(Math.ceil(PASTE_AS_FILE_CHARS / 10));
    const box = screen.getByRole('textbox', { name: 'Сообщение' });
    fireEvent.paste(box, {
      clipboardData: { files: [], getData: (t: string) => (t === 'text/plain' ? long : '') },
    });
    await waitFor(() => expect(d.uploads).toHaveLength(1));
    expect(d.uploads[0]!.name).toMatch(/^вставленный-текст-\d+\.txt$/);
    expect(await (d.uploads[0]!.body as Blob).text()).toBe(long);
    expect((box as HTMLTextAreaElement).value).toBe('');
    // A short paste stays text (the browser inserts it).
    fireEvent.paste(box, {
      clipboardData: { files: [], getData: () => 'коротко' },
    });
    expect(d.uploads).toHaveLength(1);
  });

  it('says when an attachment expired', async () => {
    const d = connect({
      chat: () => wireError('not_found', 'attachment `doc_small` not found', 404),
    });
    renderView();
    pick(new File(['text'], 'notes.txt', { type: 'text/plain' }));
    await waitFor(() => expect(chips()[0]).toHaveAttribute('data-status', 'ready'));
    await send('Что там?');
    await waitFor(() => expect(d.chats).toHaveLength(1));
    expect(
      await screen.findByText(/Вложение больше недоступно: истёк срок хранения/),
    ).toBeInTheDocument();
  });
});

describe('attachments: images', () => {
  it('a model without vision: a clear warning, nothing is sent', async () => {
    const d = connect({});
    renderView();
    pick(new File([new Uint8Array([0x89, 0x50, 0x4e, 0x47])], 'shot.png', { type: 'image/png' }));
    expect(await screen.findByText('Модель не понимает изображения')).toBeInTheDocument();
    await waitFor(() => expect(chips()[0]).toHaveAttribute('data-status', 'ready'));
    fireEvent.change(screen.getByRole('textbox', { name: 'Сообщение' }), {
      target: { value: 'Что на картинке?' },
    });
    expect(screen.getByRole('button', { name: 'Отправить' })).toBeDisabled();
    expect(d.uploads).toHaveLength(0);
    // Removing the image lifts the block.
    fireEvent.click(screen.getByRole('button', { name: 'Убрать «shot.png»' }));
    expect(screen.queryByText('Модель не понимает изображения')).toBeNull();
    expect(screen.getByRole('button', { name: 'Отправить' })).toBeEnabled();
  });

  it('a vision model gets the image as an image_url part; the history keeps no image data', async () => {
    const d = connect({ models: [visionModel] });
    renderView();
    pick(new File([new Uint8Array([0x89, 0x50, 0x4e, 0x47])], 'shot.png', { type: 'image/png' }));
    await waitFor(() => expect(chips()[0]).toHaveAttribute('data-status', 'ready'));
    expect(screen.queryByText('Модель не понимает изображения')).toBeNull();
    await send('Что на картинке?');
    await waitFor(() => expect(d.chats).toHaveLength(1));
    const content = d.chats[0]!.messages.at(-1)!.content as unknown as {
      type: string;
      image_url?: { url: string };
    }[];
    expect(content[0]).toEqual({ type: 'text', text: 'Что на картинке?' });
    expect(content[1]!.type).toBe('image_url');
    expect(content[1]!.image_url!.url).toMatch(/^data:image\/png;base64,/);
    expect(d.chats[0]!.nano).not.toHaveProperty('attachments');
    expect(d.uploads).toHaveLength(0);
    const stored = JSON.stringify(usePlayground.getState().sessions);
    expect(stored).toContain('shot.png');
    expect(stored).not.toContain('base64');
  });
});

describe('attachments: read the whole file', () => {
  const digestPath = '/api/v1/knowledge/documents/{id}/digest';

  it('is offered for indexed files when the daemon has the digest route, and shows the result', async () => {
    const running: Job = {
      id: 'job_1',
      kind: 'knowledge_digest',
      state: 'running',
      progress: 0.1,
      message: 'part 1 of 10',
      created_at: 0,
      started_at: 0,
      finished_at: null,
      cancel_requested: false,
      result: null,
      error: null,
    };
    const bodies: unknown[] = [];
    const d = connect({
      upload: () => jsonResponse(info({ id: 'doc_big', name: 'book.txt', kind: 'indexed' }), 201),
      openapiPaths: { [digestPath]: { post: { summary: 'Digest' } } },
    });
    d.routes['/api/v1/knowledge/documents/doc_big/digest'] = (_u: URL, init: RequestInit) => {
      bodies.push(JSON.parse(String(init.body)));
      return jsonResponse(running, 202);
    };
    d.routes['/api/v1/jobs/job_1'] = () =>
      jsonResponse({
        ...running,
        state: 'succeeded',
        progress: 1,
        result: { text: 'Книга о складе и паролях.', parts: 10 },
      });
    renderView();
    pick(new File(['x'], 'book.txt', { type: 'text/plain' }));
    await waitFor(() => expect(chips()[0]).toHaveAttribute('data-fit', 'indexed'));
    await send('О чём книга?');
    const button = await screen.findByRole('button', { name: 'Прочитать целиком' });
    await waitFor(() => expect(button).toBeEnabled());
    fireEvent.click(button);
    await waitFor(() => expect(bodies).toHaveLength(1));
    expect(bodies[0]).toEqual({ mode: 'standard', lang: 'ru' });
    expect(await screen.findByText('Книга о складе и паролях.')).toBeInTheDocument();
    expect(screen.getByText('Читаю «book.txt» целиком')).toBeInTheDocument();
    const last = [...document.querySelectorAll('[data-role="assistant"]')].at(-1)!;
    expect(last).toHaveAttribute('data-status', 'done');
  });

  it('is not offered without the digest route (older daemon)', async () => {
    connect({
      upload: () => jsonResponse(info({ id: 'doc_big', name: 'book.txt', kind: 'indexed' }), 201),
    });
    renderView();
    pick(new File(['x'], 'book.txt', { type: 'text/plain' }));
    await waitFor(() => expect(chips()[0]).toHaveAttribute('data-fit', 'indexed'));
    await send('О чём книга?');
    await screen.findByText('Ответ по файлу.');
    expect(screen.queryByRole('button', { name: 'Прочитать целиком' })).toBeNull();
  });
});
