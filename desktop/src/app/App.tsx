import { useEffect } from 'react';

import { Page } from '../components/Page';
import { ConnectionPanel } from '../daemon/ConnectionPanel';
import { useConnection } from '../daemon/store';
import { ApiView } from '../features/api/ApiView';
import { BenchmarkView } from '../features/benchmark/BenchmarkView';
import { DashboardView } from '../features/dashboard/DashboardView';
import { HardwareView } from '../features/hardware/HardwareView';
import { KnowledgeView } from '../features/knowledge/KnowledgeView';
import { MemoryView } from '../features/memory/MemoryView';
import { ModelsView } from '../features/models/ModelsView';
import { PlaygroundView } from '../features/playground/PlaygroundView';
import { RouterView } from '../features/router/RouterView';
import { RuntimesView } from '../features/runtimes/RuntimesView';
import { SettingsView } from '../features/settings/SettingsView';
import { AppShell } from '../layout/AppShell';
import { Card, CardContent } from '../shared/ui/card';
import { ConfirmProvider } from '../shared/ui/confirm-dialog';
import { Toaster } from '../shared/ui/sonner';
import type { SectionId } from './sections';
import { useUi } from './ui-store';

const VIEWS: Record<SectionId, () => React.JSX.Element> = {
  dashboard: DashboardView,
  playground: PlaygroundView,
  models: ModelsView,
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
  const section = useUi((s) => s.section);
  const phase = useConnection((s) => s.phase);
  const init = useConnection((s) => s.init);
  useEffect(() => {
    void init();
  }, [init]);

  const View = VIEWS[section];
  const connected = phase === 'connected';
  return (
    <ConfirmProvider>
      <AppShell>
        {connected || OFFLINE_OK.includes(section) ? (
          <View key={section} />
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
