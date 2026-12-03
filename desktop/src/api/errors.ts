import type { WireError } from './types';

/**
 * Error from the API layer. `code` is the server's stable `NanoError::code` for HTTP
 * errors (TD-026), or one of the client-side codes:
 * - `network`: no HTTP response at all (daemon not running, connection refused, or the
 *   daemon refused the Desktop origin — CORS — which the browser reports the same way);
 * - `timeout`: no response within the client timeout;
 * - `aborted`: cancelled by the user;
 * - `bad_response`: a 2xx response that is not the expected JSON.
 */
export class NanoApiError extends Error {
  readonly code: string;
  readonly status: number | null;
  readonly retryable: boolean;
  readonly requestId: string | null;

  constructor(
    code: string,
    message: string,
    opts: { status?: number | null; retryable?: boolean; requestId?: string | null } = {},
  ) {
    super(message);
    this.name = 'NanoApiError';
    this.code = code;
    this.status = opts.status ?? null;
    this.retryable = opts.retryable ?? false;
    this.requestId = opts.requestId ?? null;
  }

  static fromWire(w: WireError, status: number | null): NanoApiError {
    return new NanoApiError(w.code, w.message, {
      status,
      retryable: w.retryable ?? false,
      requestId: w.request_id ?? null,
    });
  }

  /** The endpoint is not mounted on this daemon (e.g. chat without an engine). */
  get isNotMounted(): boolean {
    return this.status === 404 && this.code === 'not_found' && /route/i.test(this.message);
  }
}

export function isWireErrorEnvelope(v: unknown): v is { error: WireError } {
  if (typeof v !== 'object' || v === null || !('error' in v)) return false;
  const e = (v as { error: unknown }).error;
  return (
    typeof e === 'object' &&
    e !== null &&
    typeof (e as WireError).code === 'string' &&
    typeof (e as WireError).message === 'string'
  );
}

/** Human Russian text for an error, for toasts and error states. */
export function describeError(e: unknown): string {
  if (e instanceof NanoApiError) {
    switch (e.code) {
      case 'network':
        return 'Нет ответа от демона: он не запущен, недоступен или не разрешает запросы из Desktop (CORS).';
      case 'timeout':
        return 'Демон не ответил вовремя.';
      case 'aborted':
        return 'Запрос отменён.';
      case 'permission_denied':
        return e.status === 401
          ? 'Нужен API-ключ: демон требует авторизацию (раздел «API»).'
          : `Доступ запрещён: ${e.message}`;
      case 'rate_limited':
        return 'Превышен лимит запросов демона. Повторите позже.';
      case 'unsupported':
        return `Не поддерживается: ${e.message}`;
      case 'not_ready':
        return `Демон не готов: ${e.message}`;
      default:
        return e.message || e.code;
    }
  }
  if (e instanceof Error) return e.message;
  return String(e);
}
