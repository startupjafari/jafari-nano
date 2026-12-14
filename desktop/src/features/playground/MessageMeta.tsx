import { ChevronRight } from 'lucide-react';

import { ms, num, routeLabel } from '../../lib/format';
import { Badge } from '../../shared/ui/badge';
import type { PlayMeta } from './store';

/**
 * Under an answer: the route the router chose, who executed it, measured time and
 * resources (server-side `nano.stats`, plus the Desktop's own wall clock), and the
 * explanation — decision reasons, alternatives, escalations, citations.
 */
export function MessageMeta({ meta }: { meta: PlayMeta }) {
  const n = meta.nano;
  const p = n?.provenance;
  const st = n?.stats;
  const d = p?.decision;
  return (
    <div className="flex flex-col gap-1.5 text-xs text-muted-foreground" data-meta>
      <div className="flex flex-wrap items-center gap-1.5">
        {p ? (
          <Badge data-route={p.route}>{routeLabel(p.route)}</Badge>
        ) : (
          <Badge variant="secondary">маршрут не сообщён</Badge>
        )}
        {p?.cache_layer && <Badge variant="info">кэш: {p.cache_layer}</Badge>}
        {p?.degraded && <Badge variant="warning">упрощено из-за нагрузки</Badge>}
        {p && p.escalations.length > 0 && (
          <Badge variant="warning">эскалаций: {p.escalations.length}</Badge>
        )}
        <span>
          {meta.model ?? p?.model ?? '—'}
          {p?.executor ? ` · ${p.executor}` : ''} · режим {meta.mode}
        </span>
      </div>
      <div className="flex flex-wrap gap-x-3 gap-y-0.5 tabular-nums">
        {st ? (
          <>
            <span>сервер {ms(st.total_ms)}</span>
            {st.ttft_ms != null && <span>первый токен {ms(st.ttft_ms)}</span>}
            {st.queue_ms > 0 && <span>очередь {ms(st.queue_ms)}</span>}
            {st.cpu_ms != null && <span>CPU {ms(st.cpu_ms)}</span>}
            <span>
              токены {num(st.prompt_tokens)} → {num(st.completion_tokens)}
            </span>
            {st.decode_tokens_per_s != null && <span>{num(st.decode_tokens_per_s, 1)} ток/с</span>}
          </>
        ) : (
          <span>сервер не прислал статистику</span>
        )}
        <span>в Desktop {ms(meta.clientMs)}</span>
      </div>
      {(d ||
        (p && p.escalations.length > 0) ||
        (n && n.citations.length > 0) ||
        (n && n.ignored_params.length > 0)) && (
        <details className="group">
          <summary className="flex w-fit cursor-default items-center gap-1 rounded-lg text-foreground/80 outline-none hover:text-foreground focus-visible:ring-4 focus-visible:ring-ring/20">
            <ChevronRight
              className="size-3.5 transition-transform group-open:rotate-90"
              aria-hidden
            />
            Почему этот маршрут
          </summary>
          <div className="mt-1.5 flex flex-col gap-2 rounded-lg bg-muted/40 p-3 text-sm text-foreground">
            {d && (
              <div className="flex flex-col gap-1">
                <p>
                  Класс <span className="font-semibold">{d.class}</span> (уверенность{' '}
                  {num(d.confidence * 100)} %, сложность {num(d.complexity, 2)}), решил{' '}
                  <code className="font-mono text-xs">{d.decided_by}</code>.
                </p>
                {d.reasons.length > 0 && (
                  <ol className="list-decimal pl-5 text-xs text-muted-foreground">
                    {d.reasons.map((r, i) => (
                      <li key={i}>{r}</li>
                    ))}
                  </ol>
                )}
                {d.alternatives.length > 0 && (
                  <p className="text-xs text-muted-foreground">
                    Альтернативы:{' '}
                    {d.alternatives.map(([c, pr]) => `${c} ${num(pr * 100)} %`).join(', ')}
                  </p>
                )}
              </div>
            )}
            {p && p.escalations.length > 0 && (
              <div>
                <p className="text-xs font-semibold text-foreground">
                  Эскалации (результат валидации)
                </p>
                <ul className="list-disc pl-5 text-xs text-muted-foreground">
                  {p.escalations.map((e, i) => (
                    <li key={i}>
                      {e.from} → {e.to}: {e.reason}
                    </li>
                  ))}
                </ul>
              </div>
            )}
            {n && n.citations.length > 0 && (
              <div>
                <p className="text-xs font-semibold text-foreground">Источники</p>
                <ul className="list-disc pl-5 text-xs text-muted-foreground">
                  {n.citations.map((c) => (
                    <li key={c.chunk_id}>
                      {c.source} · {num(c.score, 2)}
                    </li>
                  ))}
                </ul>
              </div>
            )}
            {n && n.ignored_params.length > 0 && (
              <p className="text-xs text-muted-foreground">
                Не применены (движок выбирает сэмплинг сам): {n.ignored_params.join(', ')}
              </p>
            )}
            <p className="font-mono text-xs text-muted-foreground">request_id: {meta.requestId}</p>
          </div>
        </details>
      )}
    </div>
  );
}
