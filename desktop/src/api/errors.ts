import { translator } from '../shared/lib/i18n';
import { apiMessages } from './messages';
import { describeReason, isKnownReason, type ReasonLike } from './reasons/describe';
import type { Combined } from './platform';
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
  /**
   * The license verdict (nano-license `Combined`) of a `409 license_confirmation_required`
   * or a license `403 permission_denied`. `null` for every other error — a plain 403 (not
   * admin, path outside the allowed dirs) has no `license`.
   */
  readonly license: Combined | null;
  /**
   * How long the server asked to wait before repeating (`Retry-After` of a `429 rate_limited`
   * or `503 resource_exhausted`), ms. `null` when the response had no usable header.
   */
  readonly retryAfterMs: number | null;
  /**
   * Localizable form of the message when the server sent one (`error.reason`: image input
   * errors `vision.*`); `describeError` shows it in the interface language.
   */
  readonly reason: ReasonLike | null;

  constructor(
    code: string,
    message: string,
    opts: {
      status?: number | null;
      retryable?: boolean;
      requestId?: string | null;
      license?: Combined | null;
      retryAfterMs?: number | null;
      reason?: ReasonLike | null;
    } = {},
  ) {
    super(message);
    this.name = 'NanoApiError';
    this.code = code;
    this.status = opts.status ?? null;
    this.retryable = opts.retryable ?? false;
    this.requestId = opts.requestId ?? null;
    this.license = opts.license ?? null;
    this.retryAfterMs = opts.retryAfterMs ?? null;
    this.reason = opts.reason ?? null;
  }

  static fromWire(
    w: WireError,
    status: number | null,
    license?: Combined | null,
    retryAfterMs?: number | null,
  ): NanoApiError {
    return new NanoApiError(w.code, w.message, {
      status,
      retryable: w.retryable ?? false,
      requestId: w.request_id ?? null,
      license: license ?? null,
      retryAfterMs: retryAfterMs ?? null,
      reason: w.reason ?? null,
    });
  }

  /** The server throttled the caller (`429 rate_limited`): wait and repeat. */
  get isRateLimited(): boolean {
    return this.code === 'rate_limited' || this.status === 429;
  }

  /** The license asks the user to confirm: repeat with `accept_license: true` after showing it. */
  get needsLicenseConfirmation(): boolean {
    return this.code === 'license_confirmation_required' && this.license !== null;
  }

  /** The license forbids the operation (403 with a verdict): cannot be overridden. */
  get licenseForbidden(): boolean {
    return this.code === 'permission_denied' && this.license !== null;
  }

  /** The endpoint is not mounted on this daemon (e.g. chat without an engine). */
  get isNotMounted(): boolean {
    return this.status === 404 && this.code === 'not_found' && /route/i.test(this.message);
  }
}

/**
 * `Retry-After` (RFC 9110 §10.2.3): delay-seconds or an HTTP-date. Returns ms, or `null` when
 * the header is absent or malformed. A date in the past is 0.
 */
export function parseRetryAfter(value: string | null, now: number = Date.now()): number | null {
  if (value === null) return null;
  const v = value.trim();
  if (/^\d+$/.test(v)) return Number(v) * 1000;
  const at = Date.parse(v);
  if (Number.isNaN(at)) return null;
  return Math.max(0, at - now);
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

const t = (key: keyof typeof apiMessages.ru, vars?: Record<string, string | number>) =>
  translator(apiMessages)(key, vars);

/** Human text for an error in the interface language, for toasts and error states. */
export function describeError(e: unknown): string {
  if (e instanceof NanoApiError) {
    if (e.reason && isKnownReason(e.reason.code)) return describeReason(e.reason);
    switch (e.code) {
      case 'network':
        return t('error.network');
      case 'timeout':
        return t('error.timeout');
      case 'aborted':
        return t('error.aborted');
      case 'permission_denied':
        return e.status === 401
          ? t('error.unauthorized')
          : t('error.forbidden', { message: e.message });
      case 'rate_limited':
        return t('error.rateLimited');
      case 'unsupported':
        return t('error.unsupported', { message: e.message });
      case 'not_ready':
        return t('error.notReady', { message: e.message });
      case 'license_confirmation_required':
        return t('error.license', { message: e.message });
      default:
        return e.message || e.code;
    }
  }
  if (e instanceof Error) return e.message;
  return String(e);
}
