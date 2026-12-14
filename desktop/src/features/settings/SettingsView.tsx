import { Monitor, Moon, Sun, Trash2 } from 'lucide-react';
import { toast } from 'sonner';

import { useUi, type ThemeChoice } from '../../app/ui-store';
import { Page, PageGrid, SPAN } from '../../components/Page';
import { KeyValues } from '../../components/data';
import { LoadingBlock, Unavailable } from '../../components/states';
import { useConnection } from '../../daemon/store';
import { useApi } from '../../hooks/useApi';
import { bytes, mib, num, resourceProfileLabel } from '../../lib/format';
import { Button } from '../../shared/ui/button';
import { SectionPanel } from '../../shared/ui/section-panel';
import { SegmentedTabs } from '../../shared/ui/segmented-tabs';
import { ToggleSwitch } from '../../shared/ui/toggle-switch';
import { usePlayground } from '../playground/store';

const THEMES: { value: ThemeChoice; label: string; icon: typeof Sun }[] = [
  { value: 'system', label: 'Как в системе', icon: Monitor },
  { value: 'light', label: 'Светлая', icon: Sun },
  { value: 'dark', label: 'Тёмная', icon: Moon },
];

const READ_ONLY_HINT = (
  <>
    Только чтение: API не принимает правки конфигурации. Меняйте{' '}
    <code className="font-mono">config.toml</code>, проверяйте{' '}
    <code className="font-mono">jafari-nano config validate</code>, источники значений —{' '}
    <code className="font-mono">jafari-nano config show --sources</code>, затем перезапустите демон.
  </>
);

export function SettingsView() {
  const theme = useUi((s) => s.theme);
  const setTheme = useUi((s) => s.setTheme);
  const conn = useConnection();
  const clearPlayground = usePlayground((s) => s.clearAll);
  const sessions = usePlayground((s) => s.sessions.length);
  const connected = conn.phase === 'connected';
  const system = useApi((c, signal) => c.system({ signal }), []);
  const runtimes = useApi((c, signal) => c.runtimes({ signal }), []);
  const bench = useApi((c, signal) => c.benchList(1, false, { signal }), []);
  const cache = useApi((c, signal) => c.cacheStats({ signal }), []);
  const memory = useApi((c, signal) => c.memoryStats({ signal }), []);
  const sys = system.data;

  return (
    <Page id="settings">
      <PageGrid>
        <SectionPanel
          className={SPAN.half}
          title="Desktop"
          subtitle="Настройки этого приложения; хранятся на этом устройстве"
        >
          <div className="flex flex-col gap-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <span className="text-label">Тема</span>
              <SegmentedTabs
                items={THEMES}
                value={theme}
                onChange={setTheme}
                aria-label="Тема"
                compact
              />
            </div>
            {conn.mode === 'tauri' && (
              <label className="flex items-center justify-between gap-3">
                <span>
                  <span className="block text-label">Запускать демон при старте</span>
                  <span className="block text-caption text-muted-foreground">
                    Если демон не найден, Desktop запустит{' '}
                    <code className="font-mono">jafari-nano serve</code> и остановит его при выходе.
                  </span>
                </span>
                <ToggleSwitch
                  checked={conn.autoStart}
                  onChange={conn.setAutoStart}
                  label="Запускать демон при старте"
                />
              </label>
            )}
            {conn.mode === 'browser' && (
              <p className="text-caption text-muted-foreground">
                Браузерный режим: адрес демона <code className="font-mono">{conn.baseUrl}</code>{' '}
                (меняется на экране подключения или переменной{' '}
                <code className="font-mono">VITE_NANO_URL</code>).
              </p>
            )}
            <div className="flex flex-wrap items-center justify-between gap-3">
              <span>
                <span className="block text-label">История Playground</span>
                <span className="block text-caption text-muted-foreground">
                  {sessions} диалогов на этом устройстве
                </span>
              </span>
              <Button
                size="md"
                variant="destructive"
                disabled={sessions === 0}
                onClick={() => {
                  clearPlayground();
                  toast.success('История очищена');
                }}
              >
                <Trash2 aria-hidden />
                Очистить
              </Button>
            </div>
          </div>
        </SectionPanel>

        <SectionPanel
          className={SPAN.half}
          title="Общие"
          subtitle="Действующие значения демона (GET /api/v1/system)"
        >
          {!connected ? (
            <p className="text-body text-muted-foreground">Нет связи с демоном.</p>
          ) : !sys ? (
            <LoadingBlock />
          ) : (
            <div className="flex flex-col gap-3">
              <KeyValues
                items={[
                  ['Версия', sys.version],
                  [
                    'Платформа',
                    `${sys.platform.distro ?? sys.platform.os} · ${sys.platform.arch}${sys.platform.wsl ? ' · WSL' : ''}`,
                  ],
                  ['Каталог данных', sys.data_dir],
                  ['Движок', sys.engine_attached ? (sys.engine ?? 'подключён') : 'не подключён'],
                ]}
              />
              <p className="text-caption text-muted-foreground">{READ_ONLY_HINT}</p>
            </div>
          )}
        </SectionPanel>

        {connected && sys && (
          <>
            <SectionPanel
              className={SPAN.half}
              title="Ресурсный профиль и лимиты CPU / RAM / GPU"
              subtitle="engine.resource_profile × класс устройства (TD-024)"
            >
              <KeyValues
                items={[
                  ['Класс устройства', sys.hardware_profile],
                  ['Ресурсный профиль', resourceProfileLabel(sys.resource_profile)],
                  ['Бюджет RAM', mib(sys.limits.ram_budget_mb)],
                  ['Параллельный инференс', num(sys.limits.max_parallel_inference)],
                  ['Моделей в памяти', num(sys.limits.max_loaded_models)],
                  ['Контекст', `${num(sys.limits.max_context_tokens)} токенов`],
                  ['Макс. уровень модели', sys.limits.max_neural_tier],
                  [
                    'GPU',
                    'устройство выбирается в [inference] (auto | cpu | gpu:N); API его не отдаёт',
                  ],
                ]}
              />
            </SectionPanel>

            <SectionPanel
              className={SPAN.half}
              title="Рантайм и хранилище"
              subtitle="Где демон берёт сборки и хранит данные"
            >
              <KeyValues
                items={[
                  ['Рантайм', sys.runtime ?? 'нет'],
                  ['Каталог рантаймов', runtimes.data?.runtime_dir ?? '—'],
                  ['Модели (по умолчанию)', `${sys.data_dir}/models`],
                  ['Результаты бенчмарков', bench.data?.results_dir ?? '—'],
                  ['База', `${sys.data_dir}/nano.db`],
                  ['Кэш промпта рантайма', mib(sys.limits.runtime_cache_ram_mb)],
                ]}
              />
            </SectionPanel>

            <SectionPanel
              className={SPAN.half}
              title="Кэш и память"
              subtitle="Включённые слои кэша и лимит памяти"
            >
              <KeyValues
                items={[
                  [
                    'Слои кэша',
                    cache.data
                      ? cache.data.layers
                          .map((l) => `${l.layer}: ${l.enabled ? 'вкл.' : 'выкл.'}`)
                          .join(', ')
                      : '—',
                  ],
                  [
                    'Память',
                    memory.data
                      ? memory.data.enabled
                        ? 'включена'
                        : 'выключена'
                      : memory.error
                        ? 'недоступна'
                        : '—',
                  ],
                  ['Лимит памяти', memory.data?.max_bytes ? bytes(memory.data.max_bytes) : '—'],
                ]}
              />
            </SectionPanel>

            <SectionPanel
              className={SPAN.half}
              title="Безопасность"
              subtitle="Как демон принимает запросы"
            >
              <KeyValues
                items={[
                  ['Адрес', `${sys.api.bind}:${sys.api.port}`],
                  ['Авторизация', sys.api.auth_required ? 'Bearer-ключ' : 'нет (только localhost)'],
                  [
                    'Лимиты',
                    `${num(sys.api.rate_limit_per_minute)}/мин · ${num(sys.api.max_body_kb)} КиБ · ${num(sys.api.request_timeout_secs)} с`,
                  ],
                  [
                    'Удалённые провайдеры',
                    'выключены по умолчанию (inference.allow_remote, TD-023)',
                  ],
                ]}
              />
            </SectionPanel>
          </>
        )}

        <Unavailable
          className={SPAN.half}
          title="Логирование, полный конфиг, правка настроек"
          reason="API не отдаёт действующую конфигурацию целиком (logging, router, knowledge, cache TTL) и не принимает изменения."
          endpoints={['GET /api/v1/config', 'PATCH /api/v1/config']}
          cli="jafari-nano config show --sources"
        />
        <Unavailable
          className={SPAN.half}
          title="Обновления"
          reason="Механизм обновлений относится к Phase 14 (упаковка и релиз) и пока не реализован."
        />
      </PageGrid>
    </Page>
  );
}
