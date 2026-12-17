import { Monitor, Moon, Plug, Sun, Trash2 } from 'lucide-react';
import { toast } from 'sonner';

import { useUi, type ThemeChoice } from '../../app/ui-store';
import { Page } from '../../components/Page';
import { QueryView, Unavailable } from '../../components/states';
import { useConnection } from '../../daemon/store';
import { useApi } from '../../hooks/useApi';
import { bytes, mib, num, plural, resourceProfileLabel } from '../../lib/format';
import { LOCALES, LOCALE_NAMES, useT } from '../../shared/lib/i18n';
import { Button } from '../../shared/ui/button';
import { useConfirm } from '../../shared/ui/confirm-dialog';
import { EmptyState } from '../../shared/ui/empty-state';
import { KeyValueList } from '../../shared/ui/key-value-list';
import { SectionPanel } from '../../shared/ui/section-panel';
import { SettingRow } from '../../shared/ui/setting-row';
import { SegmentedTabs } from '../../shared/ui/segmented-tabs';
import { ToggleSwitch } from '../../shared/ui/toggle-switch';
import { usePlayground } from '../playground/store';
import { settingsMessages } from './messages';

const THEMES: { value: ThemeChoice; label: string; icon: typeof Sun }[] = [
  { value: 'system', label: 'Как в системе', icon: Monitor },
  { value: 'light', label: 'Светлая', icon: Sun },
  { value: 'dark', label: 'Тёмная', icon: Moon },
];

const READ_ONLY_HINT = (
  <>
    Только чтение: API не принимает правки конфигурации. Меняйте{' '}
    <code className="font-mono text-xs">config.toml</code>, проверяйте{' '}
    <code className="font-mono text-xs">jafari-nano config validate</code>, источники значений —{' '}
    <code className="font-mono text-xs">jafari-nano config show --sources</code>, затем
    перезапустите демон.
  </>
);

/** A technical value (path, address): mono, read character by character (DESIGN_RULES D8). */
function tech(v: string | null | undefined) {
  return v ? <code className="font-mono text-xs">{v}</code> : null;
}

export function SettingsView() {
  const theme = useUi((s) => s.theme);
  const setTheme = useUi((s) => s.setTheme);
  const language = useUi((s) => s.language);
  const setLanguage = useUi((s) => s.setLanguage);
  const t = useT(settingsMessages);
  const conn = useConnection();
  const confirm = useConfirm();
  const clearPlayground = usePlayground((s) => s.clearAll);
  const sessions = usePlayground((s) => s.sessions.length);
  const connected = conn.phase === 'connected';
  const system = useApi((c, signal) => c.system({ signal }), []);
  const runtimes = useApi((c, signal) => c.runtimes({ signal }), []);
  const bench = useApi((c, signal) => c.benchList(1, false, { signal }), []);
  const cache = useApi((c, signal) => c.cacheStats({ signal }), []);
  const memory = useApi((c, signal) => c.memoryStats({ signal }), []);
  const sys = system.data;

  async function clearHistory() {
    const ok = await confirm({
      title: 'Очистить историю Playground?',
      description: `${sessions} ${plural(sessions, 'диалог', 'диалога', 'диалогов')} и все их сообщения будут удалены с этого устройства.`,
      confirmLabel: 'Очистить',
      destructive: true,
    });
    if (!ok) return;
    clearPlayground();
    toast.success('История очищена');
  }

  return (
    <Page id="settings">
      <div className="grid gap-4 lg:grid-cols-2">
        <SectionPanel
          title="Desktop"
          subtitle="Настройки этого приложения; хранятся на этом устройстве"
          bodyClassName="py-0"
        >
          <SettingRow title="Тема">
            <SegmentedTabs
              items={THEMES}
              value={theme}
              onChange={setTheme}
              aria-label="Тема"
              compact
            />
          </SettingRow>
          <SettingRow title={t('language')} desc={t('languageDesc')}>
            <SegmentedTabs
              items={LOCALES.map((l) => ({ value: l, label: LOCALE_NAMES[l] }))}
              value={language}
              onChange={setLanguage}
              aria-label={t('language')}
              compact
            />
          </SettingRow>
          {conn.mode === 'tauri' && (
            <SettingRow
              title="Запускать демон при старте"
              htmlFor="autostart"
              desc={
                <>
                  Если демон не найден, Desktop запустит{' '}
                  <code className="font-mono text-xs">jafari-nano serve</code> и остановит его при
                  выходе.
                </>
              }
            >
              <ToggleSwitch id="autostart" checked={conn.autoStart} onChange={conn.setAutoStart} />
            </SettingRow>
          )}
          {conn.mode === 'browser' && (
            <SettingRow
              title="Адрес демона"
              desc={
                <>
                  Браузерный режим: меняется на экране подключения или переменной{' '}
                  <code className="font-mono text-xs">VITE_NANO_URL</code>.
                </>
              }
            >
              <code className="font-mono text-xs" data-selectable>
                {conn.baseUrl}
              </code>
            </SettingRow>
          )}
          <SettingRow
            title="История Playground"
            desc={`${sessions} ${plural(sessions, 'диалог', 'диалога', 'диалогов')} на этом устройстве`}
          >
            <Button
              size="md"
              variant="destructive"
              disabled={sessions === 0}
              onClick={() => void clearHistory()}
            >
              <Trash2 aria-hidden />
              Очистить
            </Button>
          </SettingRow>
        </SectionPanel>

        <SectionPanel title="Общие" subtitle="Действующие значения демона (GET /api/v1/system)">
          {!connected ? (
            <EmptyState
              icon={<Plug className="size-6" aria-hidden />}
              title="Демон не подключён"
              description="Нет связи с демоном. Значения появятся, когда Desktop к нему подключится: адрес и запуск — в разделе «API»."
            />
          ) : (
            <QueryView state={system} lines={4}>
              {(d) => (
                <div className="flex flex-col gap-3">
                  <KeyValueList
                    items={[
                      ['Версия', d.version],
                      [
                        'Платформа',
                        `${d.platform.distro ?? d.platform.os} · ${d.platform.arch}${d.platform.wsl ? ' · WSL' : ''}`,
                      ],
                      ['Каталог данных', tech(d.data_dir)],
                      ['Движок', d.engine_attached ? (d.engine ?? 'подключён') : 'не подключён'],
                    ]}
                  />
                  <p className="text-xs text-muted-foreground">{READ_ONLY_HINT}</p>
                </div>
              )}
            </QueryView>
          )}
        </SectionPanel>

        {connected && sys && (
          <>
            <SectionPanel
              title="Ресурсный профиль и лимиты CPU / RAM / GPU"
              subtitle="engine.resource_profile × класс устройства (TD-024); GPU выбирается в [inference]"
            >
              <KeyValueList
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
                    <span key="gpu" className="text-muted-foreground">
                      API не отдаёт · <code className="font-mono text-xs">auto | cpu | gpu:N</code>
                    </span>,
                  ],
                ]}
              />
            </SectionPanel>

            <SectionPanel
              title="Рантайм и хранилище"
              subtitle="Где демон берёт сборки и хранит данные"
            >
              <KeyValueList
                items={[
                  ['Рантайм', sys.runtime ?? 'нет'],
                  ['Каталог рантаймов', tech(runtimes.data?.runtime_dir)],
                  ['Модели (по умолчанию)', tech(`${sys.data_dir}/models`)],
                  ['Результаты бенчмарков', tech(bench.data?.results_dir)],
                  ['База', tech(`${sys.data_dir}/nano.db`)],
                  ['Кэш промпта рантайма', mib(sys.limits.runtime_cache_ram_mb)],
                ]}
              />
            </SectionPanel>

            <SectionPanel title="Кэш и память" subtitle="Включённые слои кэша и лимит памяти">
              <KeyValueList
                items={[
                  [
                    'Слои кэша',
                    cache.data
                      ? cache.data.layers
                          .map((l) => `${l.layer}: ${l.enabled ? 'вкл.' : 'выкл.'}`)
                          .join(', ')
                      : null,
                  ],
                  [
                    'Память',
                    memory.data
                      ? memory.data.enabled
                        ? 'включена'
                        : 'выключена'
                      : memory.error
                        ? 'недоступна'
                        : null,
                  ],
                  ['Лимит памяти', memory.data?.max_bytes ? bytes(memory.data.max_bytes) : null],
                ]}
              />
            </SectionPanel>

            <SectionPanel title="Безопасность" subtitle="Как демон принимает запросы">
              <KeyValueList
                items={[
                  ['Адрес', tech(`${sys.api.bind}:${sys.api.port}`)],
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
          title="Логирование, полный конфиг, правка настроек"
          reason="API не отдаёт действующую конфигурацию целиком (logging, router, knowledge, cache TTL) и не принимает изменения."
          endpoints={['GET /api/v1/config', 'PATCH /api/v1/config']}
          cli="jafari-nano config show --sources"
        />
        <Unavailable
          title="Обновления"
          reason="Механизм обновлений относится к Phase 14 (упаковка и релиз) и пока не реализован."
        />
      </div>
    </Page>
  );
}
