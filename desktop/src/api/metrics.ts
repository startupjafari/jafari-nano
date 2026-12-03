/**
 * Minimal Prometheus text-format (0.0.4) parser for `GET /metrics`, plus the few
 * aggregates the Dashboard shows. Only what the daemon emits is supported: no
 * timestamps, no exemplars. Comment/`# HELP`/`# TYPE` lines are skipped.
 */
export interface Sample {
  name: string;
  labels: Record<string, string>;
  value: number;
}

function parseLabels(s: string): Record<string, string> {
  const out: Record<string, string> = {};
  let i = 0;
  while (i < s.length) {
    while (s[i] === ',' || s[i] === ' ') i++;
    const eq = s.indexOf('=', i);
    if (eq === -1) break;
    const key = s.slice(i, eq).trim();
    i = eq + 1;
    if (s[i] !== '"') break;
    i++;
    let v = '';
    while (i < s.length && s[i] !== '"') {
      if (s[i] === '\\' && i + 1 < s.length) {
        const n = s[i + 1];
        v += n === 'n' ? '\n' : n;
        i += 2;
      } else {
        v += s[i];
        i++;
      }
    }
    i++; // closing quote
    out[key] = v;
  }
  return out;
}

function parseValue(v: string): number {
  if (v === '+Inf') return Infinity;
  if (v === '-Inf') return -Infinity;
  if (v === 'NaN') return NaN;
  return Number(v);
}

export function parsePrometheus(text: string): Sample[] {
  const out: Sample[] = [];
  for (const raw of text.split('\n')) {
    const line = raw.trim();
    if (!line || line.startsWith('#')) continue;
    let name: string;
    let labels: Record<string, string> = {};
    let rest: string;
    const brace = line.indexOf('{');
    const space = line.indexOf(' ');
    if (brace !== -1 && (space === -1 || brace < space)) {
      const close = line.lastIndexOf('}');
      if (close === -1) continue;
      name = line.slice(0, brace);
      labels = parseLabels(line.slice(brace + 1, close));
      rest = line.slice(close + 1).trim();
    } else {
      if (space === -1) continue;
      name = line.slice(0, space);
      rest = line.slice(space + 1).trim();
    }
    const value = parseValue(rest.split(/\s+/)[0] ?? '');
    if (Number.isNaN(value) && rest.split(/\s+/)[0] !== 'NaN') continue;
    out.push({ name, labels, value });
  }
  return out;
}

export function sumOf(
  samples: Sample[],
  name: string,
  filter: (labels: Record<string, string>) => boolean = () => true,
): number | null {
  let found = false;
  let sum = 0;
  for (const s of samples) {
    if (s.name === name && filter(s.labels)) {
      found = true;
      sum += s.value;
    }
  }
  return found ? sum : null;
}

/** Routes that run inference through the engine. */
export const INFERENCE_ROUTES = ['/v1/chat/completions', '/v1/completions'];

export interface InferenceTraffic {
  /** Inference HTTP requests since the daemon started (any status). */
  requests: number | null;
  /** Requests that ended with a 2xx status. */
  succeeded: number | null;
  /**
   * Mean handler time of inference requests, ms. For SSE streams this is the time until
   * the response started (the middleware measures the handler, not the whole stream).
   */
  avgLatencyMs: number | null;
}

export function inferenceTraffic(samples: Sample[]): InferenceTraffic {
  const isInference = (l: Record<string, string>) => INFERENCE_ROUTES.includes(l.route ?? '');
  const requests = sumOf(samples, 'nano_http_requests_total', isInference);
  const succeeded = sumOf(
    samples,
    'nano_http_requests_total',
    (l) => isInference(l) && (l.status ?? '').startsWith('2'),
  );
  const sum = sumOf(samples, 'nano_http_request_duration_seconds_sum', isInference);
  const count = sumOf(samples, 'nano_http_request_duration_seconds_count', isInference);
  const avgLatencyMs = sum !== null && count ? (sum / count) * 1000 : null;
  return { requests, succeeded, avgLatencyMs };
}
