import { Fragment, type ReactNode } from 'react';
import { Monitor, Moon, Plug, Sun, Trash2 } from 'lucide-react';
import { toast } from 'sonner';

import { useUi, type ThemeChoice } from '../../app/ui-store';
import { Page } from '../../components/Page';
import { QueryView, Unavailable } from '../../components/states';
import { useConnection } from '../../daemon/store';
import { useApi } from '../../hooks/useApi';
import { bytes, mib, num, resourceProfileLabel } from '../../lib/format';
import { LOCALES, LOCALE_NAMES, useT, type Translate } from '../../shared/lib/i18n';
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

const THEMES: { value: ThemeChoice; icon: typeof Sun }[] = [
  { value: 'system', icon: Monitor },
  { value: 'light', icon: Sun },
  { value: 'dark', icon: Moon },
];

type SettingsT = Translate<typeof settingsMessages.ru>;

/**
 * A translated sentence whose variables are technical values (file, command, variable):
 * each is rendered as code (DESIGN_RULES D8) where the translation puts it, so the word
 * order stays the translator's.
 */
function withCode(
  t: SettingsT,
  key: keyof typeof settingsMessages.ru,
  codes: Record<string, string>,
): ReactNode {
  const mark = (name: string) => `\u0000${name}\u0000`;
  const text = t(key, Object.fromEntries(Object.keys(codes).map((k) => [k, mark(k)])));
  return text.split('\u0000').map((part, i) =>
    i % 2 === 1 && part in codes ? (
      <code key={i} className="font-mono text-xs">
        {codes[part]}
      </code>
    ) : (
      <Fragment key={i}>{part}</Fragment>
    ),
  );
}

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
      title: t('clearTitle'),
      description: t('clearDesc', { count: sessions }),
      confirmLabel: t('clear'),
      destructive: true,
    });
    if (!ok) return;
    clearPlayground();
    toast.success(t('cleared'));
  }

  return (
    <Page id="settings">
      <div className="grid gap-4 lg:grid-cols-2">
        <SectionPanel title="Desktop" subtitle={t('desktopSubtitle')} bodyClassName="py-0">
          <SettingRow title={t('theme')}>
            <SegmentedTabs
              items={THEMES.map((th) => ({ ...th, label: t(`theme.${th.value}`) }))}
              value={theme}
              onChange={setTheme}
              aria-label={t('theme')}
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
              title={t('autostart')}
              htmlFor="autostart"
              desc={withCode(t, 'autostartDesc', { cmd: 'jafari-nano serve' })}
            >
              <ToggleSwitch id="autostart" checked={conn.autoStart} onChange={conn.setAutoStart} />
            </SettingRow>
          )}
          {conn.mode !== 'tauri' && (
            <SettingRow
              title={t('address')}
              desc={
                conn.mode === 'web'
                  ? t('addressWeb')
                  : withCode(t, 'addressBrowser', { var: 'VITE_NANO_URL' })
              }
            >
              <code className="font-mono text-xs" data-selectable>
                {conn.baseUrl}
              </code>
            </SettingRow>
          )}
          <SettingRow title={t('history')} desc={t('historyDesc', { count: sessions })}>
            <Button
              size="md"
              variant="destructive"
              disabled={sessions === 0}
              onClick={() => void clearHistory()}
            >
              <Trash2 aria-hidden />
              {t('clear')}
            </Button>
          </SettingRow>
        </SectionPanel>

        <SectionPanel title={t('generalTitle')} subtitle={t('generalSubtitle')}>
          {!connected ? (
            <EmptyState
              icon={<Plug className="size-6" aria-hidden />}
              title={t('notConnectedTitle')}
              description={t('notConnectedDesc')}
            />
          ) : (
            <QueryView state={system} lines={4}>
              {(d) => (
                <div className="flex flex-col gap-3">
                  <KeyValueList
                    items={[
                      [t('version'), d.version],
                      [
                        t('platform'),
                        `${d.platform.distro ?? d.platform.os} · ${d.platform.arch}${d.platform.wsl ? ' · WSL' : ''}`,
                      ],
                      [t('dataDir'), tech(d.data_dir)],
                      [
                        t('engine'),
                        d.engine_attached ? (d.engine ?? t('attached')) : t('notAttached'),
                      ],
                    ]}
                  />
                  <p className="text-xs text-muted-foreground">
                    {withCode(t, 'readOnly', {
                      file: 'config.toml',
                      validate: 'jafari-nano config validate',
                      sources: 'jafari-nano config show --sources',
                    })}
                  </p>
                </div>
              )}
            </QueryView>
          )}
        </SectionPanel>

        {connected && sys && (
          <>
            <SectionPanel title={t('profileTitle')} subtitle={t('profileSubtitle')}>
              <KeyValueList
                items={[
                  [t('deviceClass'), sys.hardware_profile],
                  [t('resourceProfile'), resourceProfileLabel(sys.resource_profile)],
                  [t('ramBudget'), mib(sys.limits.ram_budget_mb)],
                  [t('parallel'), num(sys.limits.max_parallel_inference)],
                  [t('loadedModels'), num(sys.limits.max_loaded_models)],
                  [t('context'), t('contextValue', { count: sys.limits.max_context_tokens })],
                  [t('maxTier'), sys.limits.max_neural_tier],
                  [
                    'GPU',
                    <span key="gpu" className="text-muted-foreground">
                      {withCode(t, 'gpuNotInApi', { values: 'auto | cpu | gpu:N' })}
                    </span>,
                  ],
                ]}
              />
            </SectionPanel>

            <SectionPanel title={t('runtimeTitle')} subtitle={t('runtimeSubtitle')}>
              <KeyValueList
                items={[
                  [t('runtime'), sys.runtime ?? t('none')],
                  [t('runtimeDir'), tech(runtimes.data?.runtime_dir)],
                  [t('modelsDir'), tech(`${sys.data_dir}/models`)],
                  [t('benchDir'), tech(bench.data?.results_dir)],
                  [t('database'), tech(`${sys.data_dir}/nano.db`)],
                  [t('promptCache'), mib(sys.limits.runtime_cache_ram_mb)],
                ]}
              />
            </SectionPanel>

            <SectionPanel title={t('cacheTitle')} subtitle={t('cacheSubtitle')}>
              <KeyValueList
                items={[
                  [
                    t('cacheLayers'),
                    cache.data
                      ? cache.data.layers
                          .map((l) => `${l.layer}: ${l.enabled ? t('on') : t('off')}`)
                          .join(', ')
                      : null,
                  ],
                  [
                    t('memory'),
                    memory.data
                      ? memory.data.enabled
                        ? t('memoryOn')
                        : t('memoryOff')
                      : memory.error
                        ? t('memoryUnavailable')
                        : null,
                  ],
                  [t('memoryLimit'), memory.data?.max_bytes ? bytes(memory.data.max_bytes) : null],
                ]}
              />
            </SectionPanel>

            <SectionPanel title={t('securityTitle')} subtitle={t('securitySubtitle')}>
              <KeyValueList
                items={[
                  [t('addressShort'), tech(`${sys.api.bind}:${sys.api.port}`)],
                  [t('auth'), sys.api.auth_required ? t('bearer') : t('noAuth')],
                  [
                    t('limits'),
                    t('limitsValue', {
                      rate: num(sys.api.rate_limit_per_minute),
                      body: num(sys.api.max_body_kb),
                      timeout: num(sys.api.request_timeout_secs),
                    }),
                  ],
                  [t('remote'), t('remoteValue')],
                ]}
              />
            </SectionPanel>
          </>
        )}

        <Unavailable
          title={t('unavail.config.title')}
          reason={t('unavail.config.reason')}
          endpoints={['GET /api/v1/config', 'PATCH /api/v1/config']}
          cli="jafari-nano config show --sources"
        />
        <Unavailable title={t('unavail.updates.title')} reason={t('unavail.updates.reason')} />
      </div>
    </Page>
  );
}
