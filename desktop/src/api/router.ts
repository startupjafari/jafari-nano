import type { DecisionRecord, EngineStats, RouterStats } from './types';

/**
 * `GET /api/v1/router/stats` returns `serde_json::Value` from the engine
 * (`nano-api::Engine::router_stats`), so its exact shape is the engine adapter's
 * choice. Accepted shapes, all real engine types:
 * - `RouterStats` itself;
 * - `EngineStats` (has `router: RouterStats` plus engine-wide counters);
 * - either of them wrapped as `{ stats | router | engine, recent | history | decisions }`.
 * Recent decisions are `DecisionRecord[]` from `nano-router::History::recent`.
 */
export interface RouterSnapshot {
  router: RouterStats | null;
  engine: EngineStats | null;
  recent: DecisionRecord[];
}

type Obj = Record<string, unknown>;

function isObj(v: unknown): v is Obj {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

function looksLikeRouterStats(v: unknown): v is RouterStats {
  return isObj(v) && typeof v.decisions === 'number' && isObj(v.by_route);
}

function looksLikeEngineStats(v: unknown): v is EngineStats {
  return isObj(v) && typeof v.requests === 'number' && typeof v.succeeded === 'number';
}

function isDecision(v: unknown): v is DecisionRecord {
  return isObj(v) && typeof v.route === 'string' && typeof v.decided_by === 'string';
}

export function normalizeRouterStats(raw: unknown): RouterSnapshot {
  const out: RouterSnapshot = { router: null, engine: null, recent: [] };
  if (!isObj(raw)) return out;
  const candidates: unknown[] = [raw, raw.stats, raw.router, raw.engine];
  for (const c of candidates) {
    if (!out.engine && looksLikeEngineStats(c)) {
      out.engine = c;
      const nested = (c as unknown as Obj).router;
      if (!out.router && looksLikeRouterStats(nested)) out.router = nested;
    }
    if (!out.router && looksLikeRouterStats(c)) out.router = c;
  }
  for (const key of ['recent', 'history', 'decisions', 'recent_decisions']) {
    const list = raw[key];
    if (Array.isArray(list)) {
      out.recent = list.filter(isDecision);
      break;
    }
    // `router.recent` inside the wrapper.
    const nested = isObj(raw.router) ? raw.router[key] : undefined;
    if (Array.isArray(nested)) {
      out.recent = nested.filter(isDecision);
      break;
    }
  }
  return out;
}
