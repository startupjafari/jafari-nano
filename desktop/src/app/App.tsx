import { Suspense, lazy, useEffect } from 'react';

import { Page } from '../components/Page';
import { ConnectionPanel } from '../daemon/ConnectionPanel';
import { useConnection } from '../daemon/store';
import { DashboardView } from '../features/dashboard/DashboardView';
import { AppShell } from '../layout/AppShell';
import { useLocale, useTranslations } from '../shared/lib/i18n';
import { Card, CardContent } from '../shared/ui/card';
import { ConfirmProvider } from '../shared/ui/confirm-dialog';
import { PageLoader } from '../shared/ui/page-loader';
import { Toaster } from '../shared/ui/sonner';
import type { SectionId } from './sections';
import { useUi } from './ui-store';

/**
 * Sections are loaded on first visit (one chunk each): the Overview opens at once, the rest of
 * the bundle is not parsed until needed — the Web UI (TD-050) loads over the network.
 */
const AgentsView = lazy(() =>
  import('../features/agents/AgentsView').then((m) => ({ default: m.AgentsView })),
);
const ApiView = lazy(() => import('../features/api/ApiView').then((m) => ({ default: m.ApiView })));
const BenchmarkView = lazy(() =>
  import('../features/benchmark/BenchmarkView').then((m) => ({ default: m.BenchmarkView })),
);
const DownloadsView = lazy(() =>
  import('../features/downloads/DownloadsView').then((m) => ({ default: m.DownloadsView })),
);
const FusionView = lazy(() =>
  import('../features/fusion/FusionView').then((m) => ({ default: m.FusionView })),
);
const HardwareView = lazy(() =>
  import('../features/hardware/HardwareView').then((m) => ({ default: m.HardwareView })),
);
const HubView = lazy(() => import('../features/hub/HubView').then((m) => ({ default: m.HubView })));
const KnowledgeView = lazy(() =>
  import('../features/knowledge/KnowledgeView').then((m) => ({ default: m.KnowledgeView })),
);
const MemoryView = lazy(() =>
  import('../features/memory/MemoryView').then((m) => ({ default: m.MemoryView })),
);
const ModelsView = lazy(() =>
  import('../features/models/ModelsView').then((m) => ({ default: m.ModelsView })),
);
const OptimizationView = lazy(() =>
  import('../features/optimization/OptimizationView').then((m) => ({
    default: m.OptimizationView,
  })),
);
const PlaygroundView = lazy(() =>
  import('../features/playground/PlaygroundView').then((m) => ({ default: m.PlaygroundView })),
);
const RouterView = lazy(() =>
  import('../features/router/RouterView').then((m) => ({ default: m.RouterView })),
);
const RuntimesView = lazy(() =>
  import('../features/runtimes/RuntimesView').then((m) => ({ default: m.RuntimesView })),
);
const SettingsView = lazy(() =>
  import('../features/settings/SettingsView').then((m) => ({ default: m.SettingsView })),
);

const VIEWS: Record<SectionId, React.ComponentType> = {
  dashboard: DashboardView,
  playground: PlaygroundView,
  models: ModelsView,
  hub: HubView,
  downloads: DownloadsView,
  optimization: OptimizationView,
  fusion: FusionView,
  agents: AgentsView,
  runtimes: RuntimesView,
  hardware: HardwareView,
  benchmark: BenchmarkView,
  knowledge: KnowledgeView,
  memory: MemoryView,
  router: RouterView,
  api: ApiView,
  settings: SettingsView,
};

/** Sections that work without a daemon (local settings). */
const OFFLINE_OK: SectionId[] = ['settings'];

export function App() {
  // Re-render the tree on a language change (texts computed outside hooks follow it too).
  useLocale();
  const section = useUi((s) => s.section);
  const phase = useConnection((s) => s.phase);
  const init = useConnection((s) => s.init);
  useEffect(() => {
    void init();
  }, [init]);

  const t = useTranslations('Common');
  const View = VIEWS[section];
  const connected = phase === 'connected';
  return (
    <ConfirmProvider>
      <AppShell>
        {connected || OFFLINE_OK.includes(section) ? (
          <Suspense fallback={<PageLoader label={t('loading')} />}>
            <View key={section} />
          </Suspense>
        ) : (
          <Page id={section}>
            <Card className="w-full max-w-2xl">
              <CardContent>
                <ConnectionPanel />
              </CardContent>
            </Card>
          </Page>
        )}
        <Toaster position="bottom-right" />
      </AppShell>
    </ConfirmProvider>
  );
}
