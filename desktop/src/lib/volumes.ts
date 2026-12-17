import type { Volume } from '../api/platform';

/**
 * The volume a SERVER path lives on: the volume whose mount point is the longest prefix of
 * the path on a path-segment boundary (`/mnt/data` holds `/mnt/data/models`, not
 * `/mnt/database`). The API has no free-space endpoint for an arbitrary directory, so the
 * Hub matches a typed destination against `GET /api/v1/hardware/report` → `storage[]`.
 *
 * Windows mount points (`C:\`) compare case-insensitively with either slash. Relative paths
 * get no answer: the daemon accepts only absolute ones.
 */
export function volumeFor(path: string, volumes: readonly Volume[]): Volume | null {
  const p = path.trim();
  if (!p) return null;
  const windows = /^[a-zA-Z]:[\\/]/.test(p);
  if (!windows && !p.startsWith('/')) return null;
  const norm = (s: string) => {
    let x = s.replace(/\\/g, '/');
    if (windows) x = x.toLowerCase();
    return x.length > 1 ? x.replace(/\/+$/, '') : x;
  };
  const target = norm(p);
  let best: Volume | null = null;
  let bestLen = -1;
  for (const v of volumes) {
    const m = norm(v.mount_point);
    const inside =
      m === '/' || /^[a-z]:$/.test(m)
        ? target.startsWith(m)
        : target === m || target.startsWith(`${m}/`);
    if (inside && m.length > bestLen) {
      best = v;
      bestLen = m.length;
    }
  }
  return best;
}
