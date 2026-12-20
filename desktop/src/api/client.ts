import { NanoApiError, isWireErrorEnvelope, parseRetryAfter } from './errors';
import type {
  Combined,
  CloneBody,
  DownloadEvent,
  DownloadList,
  DownloadRemoved,
  DownloadSettings,
  DownloadSettingsBody,
  DownloadView,
  EnqueueDownloadBody,
  ExportBody,
  FusionAnalyzeBody,
  FusionCompatibilityReport,
  FusionMergeBody,
  GenomeConvertBody,
  GenomeOptimizeBody,
  GenomeInspect,
  HardwareReportParams,
  HardwareReportV1,
  HubModelResponse,
  HubSearchPage,
  HubSearchParams,
  HubSources,
  LicenseAccepted,
  LicenseAcceptances,
  LicenseBody,
  LicenseEvaluation,
  ModelFilesResponse,
  ModelProvenanceResponse,
  ModelRecordWire,
  MoveBody,
  PlanBody,
  PlanResponse,
  RecommendResponse,
} from './platform';
import { readSse } from './sse';
import type {
  AddDocumentRequest,
  DigestRequest,
  AddModelRequest,
  BenchList,
  BenchRunRequest,
  CacheStats,
  ChatChunk,
  ChatRequest,
  Health,
  HardwareReport,
  Job,
  JobEvent,
  JobsEvent,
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
  StorageDirs,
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

  /** `fetch` was injected (tests): uploads go through it too, without byte progress. */
  private readonly customFetch: boolean;

  constructor(opts: ClientOptions) {
    this.baseUrl = opts.baseUrl.replace(/\/+$/, '');
    this.apiKey = opts.apiKey?.trim() || null;
    this.customFetch = opts.fetch !== undefined;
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

  /** The `NanoApiError` of a non-2xx response (envelope, license verdict, request id). */
  async errorFrom(res: Response): Promise<NanoApiError> {
    const requestId = res.headers.get('x-request-id');
    const retryAfterMs = parseRetryAfter(res.headers.get('retry-after'));
    let body: unknown = null;
    try {
      body = await res.json();
    } catch {
      /* not JSON */
    }
    if (isWireErrorEnvelope(body)) {
      // License gate (409/403): the verdict travels next to the error (`routes/mod.rs`).
      const license =
        'license' in body && typeof (body as { license: unknown }).license === 'object'
          ? ((body as { license: Combined }).license ?? null)
          : null;
      return NanoApiError.fromWire(body.error, res.status, license, retryAfterMs);
    }
    return new NanoApiError(`http_${res.status}`, `HTTP ${res.status} ${res.statusText}`.trim(), {
      status: res.status,
      requestId,
      retryAfterMs,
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

  /** Switch image input, link or unlink the vision projector (admin). */
  setModelVision(
    id: string,
    change: {
      enabled?: boolean;
      projector?: string;
      accept_license?: boolean;
      unlink?: boolean;
      delete_file?: boolean;
    },
  ) {
    return this.json<ModelStatus & { unloaded: boolean }>(
      'POST',
      `/api/v1/models/${encodeURIComponent(id)}/vision`,
      change,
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

  /** Read a whole document with a local model: a `knowledge_digest` job. */
  digestDocument(id: string, req: DigestRequest = {}) {
    return this.json<Job>(
      'POST',
      `/api/v1/knowledge/documents/${encodeURIComponent(id)}/digest`,
      req,
    );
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

  /**
   * `POST` a file as the raw body with upload progress (`onProgress(sent, total)`):
   * `XMLHttpRequest` reports sent bytes, `fetch` cannot. With an injected `fetch` (tests) or
   * without `XMLHttpRequest` it falls back to `raw` (no progress events). Errors are
   * `NanoApiError` like every other call.
   */
  async postFile(
    path: string,
    file: Blob,
    opts: {
      onProgress?: (sent: number, total: number) => void;
      signal?: AbortSignal;
      timeoutMs?: number;
    } = {},
  ): Promise<Response> {
    const headers = { 'Content-Type': 'application/octet-stream' };
    if (this.customFetch || typeof XMLHttpRequest === 'undefined') {
      return this.raw('POST', path, {
        body: file,
        headers,
        signal: opts.signal,
        timeoutMs: opts.timeoutMs,
      });
    }
    const all = this.headers(headers);
    return new Promise<Response>((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open('POST', `${this.baseUrl}${path}`);
      for (const [k, v] of Object.entries(all)) xhr.setRequestHeader(k, v);
      xhr.timeout = opts.timeoutMs ?? this.timeoutMs;
      xhr.responseType = 'text';
      xhr.upload.onprogress = (e) =>
        opts.onProgress?.(e.loaded, e.lengthComputable ? e.total : file.size);
      const onAbort = () => xhr.abort();
      opts.signal?.addEventListener('abort', onAbort, { once: true });
      const done = () => opts.signal?.removeEventListener('abort', onAbort);
      xhr.onload = () => {
        done();
        const h = new Headers();
        for (const line of xhr
          .getAllResponseHeaders()
          .trim()
          .split(/[\r\n]+/)) {
          const i = line.indexOf(':');
          if (i > 0) h.append(line.slice(0, i).trim(), line.slice(i + 1).trim());
        }
        // `Response` refuses a body with 1xx/204/304; uploads answer 2xx/4xx/5xx.
        resolve(
          new Response(xhr.responseText, {
            status: xhr.status,
            statusText: xhr.statusText,
            headers: h,
          }),
        );
      };
      xhr.onerror = () => {
        done();
        reject(new NanoApiError('network', 'the upload failed'));
      };
      xhr.ontimeout = () => {
        done();
        reject(new NanoApiError('timeout', `no response in ${xhr.timeout} ms`));
      };
      xhr.onabort = () => {
        done();
        reject(new NanoApiError('aborted', 'cancelled'));
      };
      xhr.send(file);
    });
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

  // ------------------------------------------------------------ library (ТЗ-3)

  modelFiles(id: string, opts?: RequestOptions) {
    return this.get<ModelFilesResponse>(`/api/v1/models/${encodeURIComponent(id)}/files`, opts);
  }

  modelProvenance(id: string, opts?: RequestOptions) {
    return this.get<ModelProvenanceResponse>(
      `/api/v1/models/${encodeURIComponent(id)}/provenance`,
      opts,
    );
  }

  /** Synchronous: the updated record. Admin. */
  renameModel(id: string, displayName: string) {
    return this.json<ModelRecordWire>('POST', `/api/v1/models/${encodeURIComponent(id)}/rename`, {
      display_name: displayName,
    });
  }

  /** Job `model_clone`; result: the new record (always in the models directory). Admin. */
  cloneModel(id: string, body: CloneBody) {
    return this.json<Job>('POST', `/api/v1/models/${encodeURIComponent(id)}/clone`, body);
  }

  /** Job `model_move` to a server directory (allowed dirs). Admin. */
  moveModel(id: string, body: MoveBody) {
    return this.json<Job>('POST', `/api/v1/models/${encodeURIComponent(id)}/move`, body);
  }

  /** Job `model_export` into `<destination>/<id>/` on the server. Admin. */
  exportModel(id: string, body: ExportBody) {
    return this.json<Job>('POST', `/api/v1/models/${encodeURIComponent(id)}/export`, body);
  }

  // ------------------------------------------------------------ hub

  hubSources(opts?: RequestOptions) {
    return this.get<HubSources>('/api/v1/hub/sources', opts);
  }

  hubSearch(params: HubSearchParams, opts?: RequestOptions) {
    return this.get<HubSearchPage>(
      `/api/v1/hub/search${qs({ ...params })}`,
      // Remote catalogs can be slow; the daemon has its own HTTP timeouts.
      { timeoutMs: 60_000, ...opts },
    );
  }

  /** `id` is one path segment: the whole repo id (with its slash) is URL-encoded. */
  hubModel(source: string, id: string, revision?: string | null, opts?: RequestOptions) {
    return this.get<HubModelResponse>(
      `/api/v1/hub/models/${encodeURIComponent(source)}/${encodeURIComponent(id)}${qs({ revision })}`,
      { timeoutMs: 60_000, ...opts },
    );
  }

  hubPlan(body: PlanBody, opts?: RequestOptions) {
    return this.json<PlanResponse>('POST', '/api/v1/hub/plan', body, {
      timeoutMs: 60_000,
      ...opts,
    });
  }

  // ------------------------------------------------------------ downloads

  downloads(opts?: RequestOptions) {
    return this.get<DownloadList>('/api/v1/downloads', opts);
  }

  download(id: string, opts?: RequestOptions) {
    return this.get<DownloadView>(`/api/v1/downloads/${encodeURIComponent(id)}`, opts);
  }

  /**
   * Plan → queue → auto-register. `409 license_confirmation_required` carries the verdict in
   * `NanoApiError.license`; repeat with `accept_license: true` once the user agreed. Admin.
   */
  enqueueDownload(body: EnqueueDownloadBody) {
    return this.json<DownloadView>('POST', '/api/v1/downloads', body, { timeoutMs: 60_000 });
  }

  pauseDownload(id: string) {
    return this.json<DownloadView>('POST', `/api/v1/downloads/${encodeURIComponent(id)}/pause`);
  }

  resumeDownload(id: string) {
    return this.json<DownloadView>('POST', `/api/v1/downloads/${encodeURIComponent(id)}/resume`);
  }

  /** Cancel (if unfinished) and forget; completed files stay on the server. Admin. */
  removeDownload(id: string) {
    return this.json<DownloadRemoved>('DELETE', `/api/v1/downloads/${encodeURIComponent(id)}`);
  }

  downloadSettings(opts?: RequestOptions) {
    return this.get<DownloadSettings>('/api/v1/downloads/settings', opts);
  }

  /** Runtime only (until the daemon restarts). `rate_limit_bps: 0` = unlimited, `null` = keep. */
  setDownloadSettings(body: DownloadSettingsBody) {
    return this.json<DownloadSettings>('POST', '/api/v1/downloads/settings', body);
  }

  /**
   * Follow `GET /api/v1/downloads/events` until the stream ends or `signal` aborts. Read with
   * `fetch` (not `EventSource`: it cannot send the Bearer key). Current daemons send a
   * `snapshot` first and after every `lagged`; older ones send none — then call `downloads()`
   * after `onOpen`. Resolves when the server closes the stream; `503 resource_exhausted`
   * (too many event streams) and other HTTP errors are thrown before `onOpen`.
   */
  streamDownloadEvents(h: {
    onEvent: (e: DownloadEvent) => void;
    onOpen?: () => void;
    signal?: AbortSignal;
  }): Promise<void> {
    return this.streamEvents<DownloadEvent>('/api/v1/downloads/events', h);
  }

  /**
   * Follow one job: `GET /api/v1/jobs/{id}/events`. The first frame is a `snapshot`, the last
   * one `done` (then the server closes the stream). `lastEventId` resumes after a dropped
   * connection: buffered log lines newer than it are replayed after the snapshot. `onEvent`
   * receives the SSE `id:` of the frame — pass the last one as `lastEventId` when reconnecting.
   * `404 not_found` (unknown job, or a daemon without the route) and `503 resource_exhausted`
   * are thrown before `onOpen`.
   */
  streamJobEvents(
    id: string,
    h: {
      onEvent: (e: JobEvent, eventId: string | null) => void;
      onOpen?: () => void;
      signal?: AbortSignal;
      lastEventId?: string | null;
    },
  ): Promise<void> {
    return this.streamEvents<JobEvent>(
      `/api/v1/jobs/${encodeURIComponent(id)}/events`,
      h,
      h.lastEventId ? { 'Last-Event-ID': h.lastEventId } : {},
    );
  }

  /**
   * Follow every job visible to the key: `GET /api/v1/jobs/events`. A `snapshot` of up to 100
   * jobs comes first and after every `lagged`; the stream continues past `done` frames.
   */
  streamJobsEvents(h: {
    onEvent: (e: JobsEvent, eventId: string | null) => void;
    onOpen?: () => void;
    signal?: AbortSignal;
  }): Promise<void> {
    return this.streamEvents<JobsEvent>('/api/v1/jobs/events', h);
  }

  /** Read an SSE route whose frames carry JSON with a `type` field. */
  private async streamEvents<E>(
    path: string,
    h: {
      onEvent: (e: E, eventId: string | null) => void;
      onOpen?: () => void;
      signal?: AbortSignal;
    },
    headers: Record<string, string> = {},
  ): Promise<void> {
    const res = await this.raw('GET', path, {
      headers: { Accept: 'text/event-stream', ...headers },
      signal: h.signal,
      timeoutMs: 0,
    });
    if (!res.ok) throw await this.errorFrom(res);
    if (!res.body) throw new NanoApiError('bad_response', 'the stream has no body');
    h.onOpen?.();
    try {
      for await (const ev of readSse(res.body, h.signal)) {
        if (h.signal?.aborted) break;
        let data: unknown;
        try {
          data = JSON.parse(ev.data);
        } catch {
          continue; // not ours: ignore rather than break the stream
        }
        if (data && typeof data === 'object' && 'type' in data) h.onEvent(data as E, ev.id);
      }
    } catch (e) {
      if (h.signal?.aborted) throw new NanoApiError('aborted', 'cancelled');
      throw new NanoApiError('network', e instanceof Error ? e.message : String(e));
    }
    if (h.signal?.aborted) throw new NanoApiError('aborted', 'cancelled');
  }

  // ------------------------------------------------------------ storage

  /**
   * Server directories where server paths are accepted (models dir, `inference.allowed_dirs`,
   * downloads dir) with free space. Admin; `403` otherwise, `404` on older daemons.
   */
  storageDirs(opts?: RequestOptions) {
    return this.get<StorageDirs>('/api/v1/storage/dirs', opts);
  }

  // ------------------------------------------------------------ licenses

  licenseEvaluate(body: LicenseBody, opts?: RequestOptions) {
    return this.json<LicenseEvaluation>('POST', '/api/v1/license/evaluate', body, opts);
  }

  licenseAccept(body: LicenseBody) {
    return this.json<LicenseAccepted>('POST', '/api/v1/license/accept', body);
  }

  licenseAcceptances(opts?: RequestOptions) {
    return this.get<LicenseAcceptances>('/api/v1/license/acceptances', opts);
  }

  // ------------------------------------------------------------ hardware (ТЗ-3)

  /** `bandwidth` (~1 s) and `disk` (256 MiB write+read in a server dir) are admin-only. */
  hardwareReport(params: HardwareReportParams = {}, opts?: RequestOptions) {
    const measuring = params.bandwidth || params.disk;
    return this.get<HardwareReportV1>(
      `/api/v1/hardware/report${qs({ bandwidth: params.bandwidth || undefined, disk: params.disk })}`,
      { timeoutMs: measuring ? 120_000 : undefined, ...opts },
    );
  }

  hardwareRecommend(model: string, context?: number, opts?: RequestOptions) {
    return this.get<RecommendResponse>(`/api/v1/hardware/recommend${qs({ model, context })}`, opts);
  }

  // ------------------------------------------------------------ genome

  genomeInspect(model: string, opts?: RequestOptions) {
    return this.get<GenomeInspect>(`/api/v1/genome/inspect/${encodeURIComponent(model)}`, opts);
  }

  /** Job `genome_verify` (reads every byte). */
  genomeVerify(model: string) {
    return this.json<Job>('POST', `/api/v1/genome/verify/${encodeURIComponent(model)}`);
  }

  /** Job `genome_convert` (safetensors → `.jng`, one codec policy). Admin; license gate. */
  genomeConvert(body: GenomeConvertBody) {
    return this.json<Job>('POST', '/api/v1/genome/convert', body, { timeoutMs: 60_000 });
  }

  /**
   * Job `genome_optimize` (multi-stage nano-pipeline with Quality Guard; reports `stage`).
   * Admin; license gate (`quantize`, `modify_weights`, `create_derivative`).
   */
  genomeOptimize(body: GenomeOptimizeBody) {
    return this.json<Job>('POST', '/api/v1/genome/optimize', body, { timeoutMs: 60_000 });
  }

  // ------------------------------------------------------------ fusion

  fusionAnalyze(body: FusionAnalyzeBody, opts?: RequestOptions) {
    return this.json<FusionCompatibilityReport>('POST', '/api/v1/fusion/analyze', body, {
      timeoutMs: 120_000,
      ...opts,
    });
  }

  /** Job `fusion_merge`. Admin; license gate (`merge`, then `create_derivative`). */
  fusionMerge(body: FusionMergeBody) {
    return this.json<Job>('POST', '/api/v1/fusion/merge', body, { timeoutMs: 60_000 });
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
