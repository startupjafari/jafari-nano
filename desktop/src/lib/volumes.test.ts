import { describe, expect, it } from 'vitest';

import type { Volume } from '../api/platform';
import { volumeFor } from './volumes';

const vol = (mount_point: string, free_bytes = 1): Volume => ({
  mount_point,
  source: 'dev',
  fs_type: 'ext4',
  kind: 'ssd',
  device: null,
  model: null,
  rotational: false,
  removable: false,
  read_only: false,
  total_bytes: 10,
  free_bytes,
  note: null,
});

describe('volumeFor (free space of a server directory)', () => {
  const vols = [vol('/'), vol('/mnt/data'), vol('/mnt/data/fast'), vol('/home')];

  it('picks the longest mount point on a segment boundary', () => {
    expect(volumeFor('/mnt/data/models', vols)?.mount_point).toBe('/mnt/data');
    expect(volumeFor('/mnt/data/fast/x', vols)?.mount_point).toBe('/mnt/data/fast');
    expect(volumeFor('/mnt/database', vols)?.mount_point).toBe('/');
    expect(volumeFor('/mnt/data/', vols)?.mount_point).toBe('/mnt/data');
    expect(volumeFor('/srv', vols)?.mount_point).toBe('/');
  });

  it('relative or empty paths have no volume', () => {
    expect(volumeFor('models', vols)).toBeNull();
    expect(volumeFor('  ', vols)).toBeNull();
  });

  it('Windows drives, any case and slash', () => {
    const w = [vol('C:\\'), vol('D:\\')];
    expect(volumeFor('d:/models', w)?.mount_point).toBe('D:\\');
    expect(volumeFor('C:\\Users\\me', w)?.mount_point).toBe('C:\\');
  });

  it('no matching volume', () => {
    expect(volumeFor('/x', [vol('/home')])).toBeNull();
  });
});
