# StudentHub × Jafari Nano: очередь и пул воркеров

**Не делайте так:** один Nano на слабой машине, в который бэкенд StudentHub напрямую шлёт
запросы тысяч пользователей. Один инстанс на CPU обслуживает 1–2 генерации одновременно
(`max_parallel_inference` профиля), остальное ждёт в очереди или получает
`503 resource_exhausted` / `429 rate_limited`. Это защита инстанса, а не способ
масштабирования.

**Делайте так:** запросы пользователей становятся задачами в очереди, которая у
StudentHub уже есть (BullMQ/Redis), а задачи разбирают воркеры. Каждый воркер ходит в
«свой» Nano, и инстансов столько, сколько нужно под нагрузку.

```
 браузер ──► StudentHub API ──► очередь (BullMQ/Redis) ──► воркер 1 ──► Nano A (машина 1)
                 ▲                                    ├─► воркер 2 ──► Nano A
                 │  WS/poll: результат задачи         ├─► воркер 3 ──► Nano B (машина 2)
                 └────────────────────────────────────┴─► воркер N ──► Nano …
```

## Правила

1. **Конкурентность воркеров на инстанс = `max_parallel_inference`** этого инстанса (см.
   `GET /api/v1/system` → `limits.max_parallel_inference`). Больше не ускорит: лишние
   запросы встанут в очередь внутри Nano или получат 503.
2. **Масштабирование — числом инстансов** (машины/контейнеры с собственным Nano и моделью),
   а не потоками к одному. Один daemon на data dir; на одной машине — несколько data dir
   и портов, если хватает RAM и ядер (`jafari-nano doctor`).
3. **Backpressure.** `429` и `503` несут `Retry-After`: задача возвращается в очередь с
   задержкой (BullMQ `moveToDelayed`/backoff), воркер не долбит инстанс повторно.
   `retryable: true` в теле ошибки — признак, что повтор имеет смысл; `invalid_input`,
   `unsupported`, `not_found` повторять бесполезно.
4. **Таймаут и отмена.** Ставьте `X-Request-Id = id задачи`. Если пользователь ушёл или
   задачу отменили, `POST /api/v1/requests/{id}/cancel` (или закрытие стрима) останавливает
   генерацию. Таймаут задачи в очереди ≥ `api.request_timeout_secs`.
5. **Идемпотентность.** Повтор задачи с тем же входом безопасен (Nano ничего не меняет при
   генерации); результат сохраняйте по id задачи.
6. **Ключи.** Отдельный API-ключ на StudentHub (`jafari-nano api-keys create studenthub
   --tenant studenthub`), `api.require_auth = true`; Nano за обратным прокси или во
   внутренней сети, `cors_origins` пустой (браузер ходит в StudentHub, не в Nano).
7. **Наблюдаемость.** `/metrics` каждого инстанса в Prometheus/Grafana (или Jafari Charts,
   см. `examples/charts`): `nano_http_rejected_total{reason="concurrency"}` растёт — нужен
   ещё инстанс; `nano_inference_queue_depth` > 0 долго — воркеров больше, чем слотов.

## Демо без зависимостей

`worker_pool.py` — то же самое на stdlib: очередь в SQLite (вместо Redis), N процессов-
воркеров на M инстансов Nano, backoff по `Retry-After`, отмена по таймауту.

```bash
# два инстанса (у каждого свой каталог состояния, data dir и порт); модель smol зарегистрирована в обоих
DEPLOY_STATE_DIR=.deploy/a DEPLOY_PORT_API=8691 ./deploy.sh up
DEPLOY_STATE_DIR=.deploy/b DEPLOY_PORT_API=8692 ./deploy.sh up

python3 examples/studenthub/worker_pool.py enqueue --model smol "Кратко: что такое SSE?" "Переведи: hello" ...
NANO_URLS=http://127.0.0.1:8691,http://127.0.0.1:8692 \
  python3 examples/studenthub/worker_pool.py work --per-instance 1
python3 examples/studenthub/worker_pool.py results
```

## BullMQ (боевой вариант, TypeScript)

```ts
import { Worker } from 'bullmq';
import { NanoClient, NanoError } from '@jafari/nano-client';   // sdk/typescript

const nano = new NanoClient(process.env.NANO_URL!, { apiKey: process.env.NANO_KEY });
const slots = Number(process.env.NANO_SLOTS ?? 1);               // = max_parallel_inference

new Worker('ai', async (job) => {
  try {
    const r = await nano.chat({ model: job.data.model, messages: job.data.messages, max_tokens: 512 },
                              { requestId: `job-${job.id}` });
    return { text: r.choices[0].message.content, provenance: r.nano.provenance };
  } catch (e) {
    if (e instanceof NanoError && e.retryable) {
      await job.moveToDelayed(Date.now() + 1000 * (e.retryAfterSecs ?? 2), job.token);
      throw new DelayedError();                                    // bullmq: не считать попыткой
    }
    throw e;                                                       // invalid_input и т.п. — сразу failed
  }
}, { concurrency: slots, connection: { host: 'redis' } });
```
