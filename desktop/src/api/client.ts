import { NanoApiError, isWireErrorEnvelope } from './errors';
import { readSse } from './sse';
import type {
  AddDocumentRequest,
  AddModelRequest,
  BenchList,
  BenchRunRequest,
  CacheStats,
  ChatChunk,
  ChatRequest,
  Health,
  HardwareReport,
  Job,
  JobState,
  KnowledgeOverview,
  MemoryStats,
  ModelDetail,
  ModelStatus,
  NanoExtension,
  OpenApiDoc,
  Ready,
  RuntimeList,
  RuntimeStatus,
  SearchMode,
  SearchResults,
  SystemInfo,
  Usage,
} from './types';

/**
 * Thin typed client of the Jafari Nano HTTP API v1 (TD-026, TD-028).
 *
 * This is the only module of the Desktop that talks to the network. It holds no engine
 * logic: every method is one HTTP call. It is shaped after `sdk/typescript` (zero
 * dependencies, `fetch` + SSE) so the SDK can replace it once published.
 */
export interface ClientOptions {
  /** Base URL, e.g. `http://127.0.0.1:8690` (from `daemon.json`). */
  baseUrl: string;
  /** Bearer key when the daemon requires auth (`api.require_auth`). */
  apiKey?: string | null;
  /** Injected for tests. */
  fetch?: typeof fetch;
  /** Per-request timeout for non-streaming calls, ms. */
  timeoutMs?: number;
}

export interface RequestOptions {
  signal?: AbortSignal;
  timeoutMs?: number;
  /** Statuses whose JSON body is returned instead of thrown (e.g. `/ready` → 503). */
  acceptStatus?: number[];
}

export interface StreamResult {
  requestId: string;
  text: string;
  model: string | null;
  finishReason: string | null;
  nano: NanoExtension | null;
  usage: Usage | null;
  /** Wall-clock time measured by the Desktop, ms (request sent → stream ended). */
  clientMs: number;
  /** Time until the first content token, ms (client-measured). */
  clientTtftMs: number | null;
}

export interface StreamHandlers {
  onDelta?: (text: string) => void;
  signal?: AbortSignal;
  /** Client-chosen request id (`X-Request-Id`) so the request can be cancelled. */
  requestId?: string;
}

const DEFAULT_TIMEOUT_MS = 20_000;

function newRequestId(): string {
  const c = globalThis.crypto;
  if (c && 'randomUUID' in c) return `desk-${c.randomUUID()}`;
  return `desk-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

function qs(params: Record<string, string | number | boolean | undefined | null>): string {
  const sp = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null && v !== '') sp.set(k, String(v));
  }
  const s = sp.toString();
  return s ? `?${s}` : '';
}

export class NanoClient {
  readonly baseUrl: string;
  private readonly apiKey: string | null;
  private readonly fetchImpl: typeof fetch;
  private readonly timeoutMs: number;

  constructor(opts: ClientOptions) {
    this.baseUrl = opts.baseUrl.replace(/\/+$/, '');
    this.apiKey = opts.apiKey?.trim() || null;
    this.fetchImpl = opts.fetch ?? ((input, init) => globalThis.fetch(input, init));
    this.timeoutMs = opts.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  }

  private headers(extra: Record<string, string> = {}): Record<string, string> {
    const h: Record<string, string> = { Accept: 'application/json', ...extra };
    if (this.apiKey) h.Authorization = `Bearer ${this.apiKey}`;
    return h;
  }

  /** One HTTP call with a timeout; maps every failure to `NanoApiError`. */
  async raw(
    method: string,
    path: string,
    init: { body?: BodyInit; headers?: Record<string, string> } & RequestOptions = {},
  ): Promise<Response> {
    const ctl = new AbortController();
    const timeout = init.timeoutMs ?? this.timeoutMs;
    let timedOut = false;
    const timer =
      timeout > 0
        ? setTimeout(() => {
            timedOut = true;
            ctl.abort();
          }, timeout)
        : null;
    const onAbort = () => ctl.abort();
    if (init.signal) {
      if (init.signal.aborted) ctl.abort();
      else init.signal.addEventListener('abort', onAbort, { once: true });
    }
    try {
      return await this.fetchImpl(`${this.baseUrl}${path}`, {
        method,
        headers: this.headers(init.headers),
        body: init.body,
        signal: ctl.signal,
      });
    } catch (e) {
      if (timedOut) throw new NanoApiError('timeout', `no response in ${timeout} ms`);
      if (init.signal?.aborted) throw new NanoApiError('aborted', 'cancelled');
      throw new NanoApiError('network', e instanceof Error ? e.message : String(e));
    } finally {
      if (timer) clearTimeout(timer);
      init.signal?.removeEventListener('abort', onAbort);
    }
  }

  private async errorFrom(res: Response): Promise<NanoApiError> {
    const requestId = res.headers.get('x-request-id');
    let body: unknown = null;
    try {
      body = await res.json();
    } catch {
      /* not JSON */
    }
    if (isWireErrorEnvelope(body)) return NanoApiError.fromWire(body.error, res.status);
    return new NanoApiError(`http_${res.status}`, `HTTP ${res.status} ${res.statusText}`.trim(), {
      status: res.status,
      requestId,
    });
  }

  async json<T>(
    method: string,
    path: string,
    body?: unknown,
    opts: RequestOptions = {},
  ): Promise<T> {
    const res = await this.raw(method, path, {
      ...opts,
      body: body === undefined ? undefined : JSON.stringify(body),
      headers: body === undefined ? {} : { 'Content-Type': 'application/json' },
    });
    if (!res.ok && !opts.acceptStatus?.includes(res.status)) throw await this.errorFrom(res);
    try {
      return (await res.json()) as T;
    } catch {
      throw new NanoApiError('bad_response', `${method} ${path}: the response is not JSON`, {
        status: res.status,
      });
    }
  }

  private get<T>(path: string, opts?: RequestOptions) {
    return this.json<T>('GET', path, undefined, opts);
  }

  // ------------------------------------------------------------ service

  health(opts?: RequestOptions) {
    return this.get<Health>('/health', { timeoutMs: 3_000, ...opts });
  }

  /** `/ready` answers 503 with the same body while not ready: both are returned. */
  ready(opts?: RequestOptions) {
    return this.get<Ready>('/ready', { acceptStatus: [503], timeoutMs: 5_000, ...opts });
  }

  async metricsText(opts?: RequestOptions): Promise<string> {
    const res = await this.raw('GET', '/metrics', opts);
    if (!res.ok) throw await this.errorFrom(res);
    return res.text();
  }

  openapi(opts?: RequestOptions) {
    return this.get<OpenApiDoc>('/openapi.json', opts);
  }

  // ------------------------------------------------------------ system

  system(opts?: RequestOptions) {
    return this.get<SystemInfo>('/api/v1/system', opts);
  }

  hardware(opts?: RequestOptions) {
    return this.get<HardwareReport>('/api/v1/hardware', opts);
  }

  // ------------------------------------------------------------ models

  async models(opts?: RequestOptions): Promise<ModelStatus[]> {
    return (await this.get<{ models: ModelStatus[] }>('/api/v1/models', opts)).models;
  }

  model(id: string, opts?: RequestOptions) {
    return this.get<ModelDetail>(`/api/v1/models/${encodeURIComponent(id)}`, opts);
  }

  addModel(req: AddModelRequest) {
    return this.json<Job>('POST', '/api/v1/models', req);
  }

  removeModel(id: string, deleteFile = false) {
    return this.json<{ removed: string; was_loaded: boolean }>(
      'DELETE',
      `/api/v1/models/${encodeURIComponent(id)}${qs({ delete_file: deleteFile || undefined })}`,
    );
  }

  loadModel(id: string) {
    return this.json<Job>('POST', `/api/v1/models/${encodeURIComponent(id)}/load`);
  }

  unloadModel(id: string) {
    return this.json<{ unloaded: string }>(
      'POST',
      `/api/v1/models/${encodeURIComponent(id)}/unload`,
    );
  }

  // ------------------------------------------------------------ runtimes

  runtimes(opts?: RequestOptions) {
    return this.get<RuntimeList>('/api/v1/runtimes', opts);
  }

  runtimeStatus(opts?: RequestOptions) {
    return this.get<RuntimeStatus>('/api/v1/runtimes/status', opts);
  }

  // ------------------------------------------------------------ benchmark

  benchList(limit = 50, full = false, opts?: RequestOptions) {
    return this.get<BenchList>(`/api/v1/benchmark${qs({ limit, full: full || undefined })}`, opts);
  }

  benchRun(req: BenchRunRequest) {
    return this.json<Job>('POST', '/api/v1/benchmark/run', req);
  }

  // ------------------------------------------------------------ knowledge

  knowledge(collection?: string, limit = 200, opts?: RequestOptions) {
    return this.get<KnowledgeOverview>(`/api/v1/knowledge${qs({ collection, limit })}`, opts);
  }

  knowledgeSearch(q: string, k = 5, collection?: string, mode?: SearchMode, opts?: RequestOptions) {
    return this.get<SearchResults>(
      `/api/v1/knowledge/search${qs({ q, k, collection, mode })}`,
      opts,
    );
  }

  addDocument(req: AddDocumentRequest) {
    return this.json<Job>('POST', '/api/v1/knowledge/documents', req);
  }

  /** Raw upload of a file (any supported format) as the request body. */
  async uploadDocument(file: Blob, source: string, collection?: string): Promise<Job> {
    const res = await this.raw('POST', `/api/v1/knowledge/documents${qs({ source, collection })}`, {
      body: file,
      headers: { 'Content-Type': 'application/octet-stream' },
      timeoutMs: 120_000,
    });
    if (!res.ok) throw await this.errorFrom(res);
    return (await res.json()) as Job;
  }

  // ------------------------------------------------------------ memory / cache

  memoryStats(opts?: RequestOptions) {
    return this.get<MemoryStats>('/api/v1/memory/stats', opts);
  }

  cacheStats(opts?: RequestOptions) {
    return this.get<CacheStats>('/api/v1/cache/stats', opts);
  }

  // ------------------------------------------------------------ router

  routerStats(opts?: RequestOptions) {
    return this.get<unknown>('/api/v1/router/stats', opts);
  }

  // ------------------------------------------------------------ jobs

  async jobs(state?: JobState, limit = 50, opts?: RequestOptions): Promise<Job[]> {
    return (await this.get<{ jobs: Job[] }>(`/api/v1/jobs${qs({ state, limit })}`, opts)).jobs;
  }

  job(id: string, opts?: RequestOptions) {
    return this.get<Job>(`/api/v1/jobs/${encodeURIComponent(id)}`, opts);
  }

  cancelJob(id: string) {
    return this.json<Job>('POST', `/api/v1/jobs/${encodeURIComponent(id)}/cancel`);
  }

  cancelRequest(id: string) {
    return this.json<{ id: string; cancelled: boolean }>(
      'POST',
      `/api/v1/requests/${encodeURIComponent(id)}/cancel`,
    );
  }

  // ------------------------------------------------------------ chat (SSE)

  /**
   * `POST /v1/chat/completions` with `stream: true`. Content deltas go to `onDelta`; the
   * final chunk's `nano` extension (provenance, measured stats) is returned. A server
   * error event after the stream started is thrown as `NanoApiError`.
   */
  async streamChat(
    req: Omit<ChatRequest, 'stream'>,
    h: StreamHandlers = {},
  ): Promise<StreamResult> {
    const requestId = h.requestId ?? newRequestId();
    const t0 = performance.now();
    const res = await this.raw('POST', '/v1/chat/completions', {
      body: JSON.stringify({ ...req, stream: true, stream_options: { include_usage: true } }),
      headers: {
        'Content-Type': 'application/json',
        'X-Request-Id': requestId,
        Accept: 'text/event-stream',
      },
      signal: h.signal,
      timeoutMs: 0,
    });
    if (!res.ok) throw await this.errorFrom(res);
    if (!res.body) throw new NanoApiError('bad_response', 'the stream has no body');
    let text = '';
    let model: string | null = null;
    let finishReason: string | null = null;
    let nano: NanoExtension | null = null;
    let usage: Usage | null = null;
    let ttft: number | null = null;
    try {
      for await (const ev of readSse(res.body)) {
        if (ev.data === '[DONE]') break;
        let chunk: unknown;
        try {
          chunk = JSON.parse(ev.data);
        } catch {
          throw new NanoApiError('bad_response', 'a stream event is not JSON');
        }
        if (isWireErrorEnvelope(chunk)) throw NanoApiError.fromWire(chunk.error, res.status);
        const c = chunk as ChatChunk;
        if (c.model) model = c.model;
        const choice = c.choices?.[0];
        const delta = choice?.delta?.content;
        if (delta) {
          if (ttft === null) ttft = performance.now() - t0;
          text += delta;
          h.onDelta?.(delta);
        }
        if (choice?.finish_reason) finishReason = choice.finish_reason;
        if (c.nano) nano = c.nano;
        if (c.usage) usage = c.usage;
      }
    } catch (e) {
      if (h.signal?.aborted) throw new NanoApiError('aborted', 'cancelled', { requestId });
      if (e instanceof NanoApiError) throw e;
      throw new NanoApiError('network', e instanceof Error ? e.message : String(e), { requestId });
    }
    // An escalation replaced the streamed draft: the final answer is in the extension.
    if (nano?.final_output !== undefined) text = nano.final_output;
    return {
      requestId,
      text,
      model,
      finishReason,
      nano,
      usage,
      clientMs: performance.now() - t0,
      clientTtftMs: ttft,
    };
  }
}
