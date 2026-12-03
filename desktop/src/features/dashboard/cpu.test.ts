import { describe, expect, it } from 'vitest';

import type { ProcessSample } from '../../api/types';
import { cpuCores, engineLabel } from './DashboardView';

const sample = (elapsed_ms: number, cpu_time_us: number | null): ProcessSample => ({
  elapsed_ms,
  rss_bytes: null,
  rss_peak_bytes: null,
  cpu_time_us,
  threads: null,
  cgroup_memory_current_bytes: null,
  cgroup_memory_peak_bytes: null,
  cgroup_cpu_usage_us: null,
});

describe('cpuCores', () => {
  it('needs two real samples', () => {
    expect(cpuCores(null, sample(1000, 5))).toBeNull();
    expect(cpuCores(sample(0, null), sample(1000, 5))).toBeNull();
    expect(cpuCores(sample(1000, 0), sample(1000, 5))).toBeNull();
  });

  it('is CPU time over wall time, in cores', () => {
    // 1.5 s of CPU over 1 s of wall time: 1.5 cores.
    expect(cpuCores(sample(0, 0), sample(1000, 1_500_000))).toBeCloseTo(1.5);
  });
});

describe('engineLabel', () => {
  it('names the engine kinds', () => {
    expect(engineLabel('nano-engine')).toBe('Nano Router');
    expect(engineLabel('pinned-model')).toBe('без роутера');
    expect(engineLabel(null)).toBe('без движка');
  });
});
