import { describe, expect, it } from 'vitest';

import { inferenceTraffic, parsePrometheus, sumOf } from './metrics';

const TEXT = `# HELP nano_http_requests_total HTTP requests.
# TYPE nano_http_requests_total counter
nano_http_requests_total{method="POST",route="/v1/chat/completions",status="200"} 3
nano_http_requests_total{method="POST",route="/v1/chat/completions",status="429"} 1
nano_http_requests_total{method="GET",route="/health",status="200"} 40
nano_http_request_duration_seconds_sum{method="POST",route="/v1/chat/completions"} 2.5
nano_http_request_duration_seconds_count{method="POST",route="/v1/chat/completions"} 4
nano_http_request_duration_seconds_bucket{route="/v1/chat/completions",le="+Inf"} 4
nano_up 1
weird{label="a \\"quoted\\" value"} NaN
`;

describe('parsePrometheus', () => {
  it('parses labels, escapes and special values; skips comments', () => {
    const s = parsePrometheus(TEXT);
    expect(s).toHaveLength(8);
    expect(s.find((x) => x.name === 'nano_up')?.value).toBe(1);
    expect(s.find((x) => x.name === 'weird')?.labels.label).toBe('a "quoted" value');
    expect(Number.isNaN(s.find((x) => x.name === 'weird')?.value)).toBe(true);
    expect(s.find((x) => x.labels.le === '+Inf')?.value).toBe(4);
  });

  it('sumOf is null for an absent metric, not zero', () => {
    const s = parsePrometheus(TEXT);
    expect(sumOf(s, 'nano_absent_total')).toBeNull();
    expect(sumOf(s, 'nano_http_requests_total')).toBe(44);
  });
});

describe('inferenceTraffic', () => {
  it('counts only inference routes and averages handler time', () => {
    const t = inferenceTraffic(parsePrometheus(TEXT));
    expect(t).toEqual({ requests: 4, succeeded: 3, avgLatencyMs: 625 });
  });

  it('reports unknowns as null on a fresh daemon', () => {
    const t = inferenceTraffic(parsePrometheus('nano_up 1\n'));
    expect(t).toEqual({ requests: null, succeeded: null, avgLatencyMs: null });
  });
});
