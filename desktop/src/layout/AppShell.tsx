import { useEffect, useRef, type ReactNode } from 'react';
import { PanelLeftClose, PanelLeftOpen } from 'lucide-react';

import { SECTIONS } from '../app/sections';
import { useUi } from '../app/ui-store';
import { useConnection } from '../daemon/store';
import { cn } from '../shared/lib/utils';
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from '../shared/ui/tooltip';

/**
 * The window: a collapsible sidebar (the eleven sections, the connection at the bottom)
 * and the content column. Collapsed, the sidebar keeps the icons (56 px) with tooltips.
 * Lines meet across the window: the sidebar header and the page header are both
 * `--h-lg` with a bottom border.
 */
export function AppShell({ children }: { children: ReactNode }) {
  const section = useUi((s) => s.section);
  const go = useUi((s) => s.go);
  const collapsed = useUi((s) => s.sidebarCollapsed);
  const toggle = useUi((s) => s.toggleSidebar);
  const main = useRef<HTMLElement>(null);
  const first = useRef(true);

  // Switching sections moves keyboard focus to the start of the content.
  useEffect(() => {
    if (first.current) {
      first.current = false;
      return;
    }
    if (!main.current?.contains(document.activeElement)) main.current?.focus();
  }, [section]);

  return (
    <TooltipProvider delayDuration={300}>
      <div className="flex h-full bg-background">
        <aside
          aria-label="Разделы"
          data-collapsed={collapsed || undefined}
          className={cn(
            'flex shrink-0 flex-col border-r border-border bg-sidebar transition-[width] duration-150',
            collapsed ? 'w-14' : 'w-(--sidebar-w)',
          )}
        >
          <div className="flex h-(--h-lg) shrink-0 items-center gap-2 border-b border-border px-3">
            <span
              aria-hidden
              className="grid size-6 shrink-0 place-items-center rounded-md bg-primary font-mono text-[11px] font-semibold text-primary-foreground"
            >
              n
            </span>
            {!collapsed && <span className="truncate text-heading">Jafari Nano</span>}
          </div>
          <nav className="flex min-h-0 flex-1 flex-col gap-0.5 overflow-y-auto p-2">
            {SECTIONS.map((s) => {
              const active = s.id === section;
              const Icon = s.icon;
              const button = (
                <button
                  key={s.id}
                  type="button"
                  aria-current={active ? 'page' : undefined}
                  aria-label={collapsed ? s.label : undefined}
                  onClick={() => go(s.id)}
                  className={cn(
                    'relative flex h-(--h-md) w-full items-center gap-2 rounded-lg px-2 text-left text-body transition-colors',
                    active
                      ? 'bg-sidebar-accent text-sidebar-accent-foreground font-medium'
                      : 'text-sidebar-foreground/80 hover:bg-muted hover:text-foreground',
                    collapsed && 'justify-center px-0',
                  )}
                >
                  {active && (
                    <span
                      aria-hidden
                      className="absolute top-1.5 bottom-1.5 left-0 w-0.5 rounded-full bg-primary"
                    />
                  )}
                  <Icon className={cn('size-4 shrink-0', active && 'text-primary')} aria-hidden />
                  {!collapsed && <span className="truncate">{s.label}</span>}
                </button>
              );
              return collapsed ? (
                <Tooltip key={s.id}>
                  <TooltipTrigger asChild>{button}</TooltipTrigger>
                  <TooltipContent side="right">{s.label}</TooltipContent>
                </Tooltip>
              ) : (
                button
              );
            })}
          </nav>
          <ConnectionFooter collapsed={collapsed} onToggle={toggle} />
        </aside>
        <main
          ref={main}
          tabIndex={-1}
          className="flex min-h-0 min-w-0 flex-1 flex-col bg-background focus:outline-none"
        >
          {children}
        </main>
      </div>
    </TooltipProvider>
  );
}

function ConnectionFooter({ collapsed, onToggle }: { collapsed: boolean; onToggle: () => void }) {
  const phase = useConnection((s) => s.phase);
  const baseUrl = useConnection((s) => s.baseUrl);
  const owner = useConnection((s) => s.daemon?.owner ?? null);
  const version = useConnection((s) => s.health?.version ?? null);
  const go = useUi((s) => s.go);
  const tone =
    phase === 'connected' ? 'bg-success' : phase === 'offline' ? 'bg-destructive' : 'bg-warning';
  const text =
    phase === 'connected'
      ? 'Подключено'
      : phase === 'offline'
        ? 'Нет связи'
        : phase === 'starting'
          ? 'Запуск…'
          : 'Подключение…';
  const host = baseUrl.replace(/^https?:\/\//, '');
  return (
    <div className="flex shrink-0 flex-col gap-1 border-t border-border p-2">
      <button
        type="button"
        onClick={() => go('api')}
        className={cn(
          'flex min-h-(--h-md) items-center gap-2 rounded-lg px-2 text-left hover:bg-muted',
          collapsed && 'justify-center px-0',
        )}
        aria-label={`Демон: ${text}, ${host}`}
        data-phase={phase}
      >
        <span aria-hidden className={cn('size-2 shrink-0 rounded-full', tone)} />
        {!collapsed && (
          <span className="min-w-0 flex-1">
            <span className="block truncate text-caption">
              {text}
              {version ? ` · v${version}` : ''}
            </span>
            <span className="block truncate font-mono text-mono text-muted-foreground">
              {host}
              {owner === 'sidecar' ? ' · sidecar' : ''}
            </span>
          </span>
        )}
      </button>
      <button
        type="button"
        onClick={onToggle}
        className={cn(
          'flex h-(--h-sm) items-center gap-2 rounded-lg px-2 text-caption text-muted-foreground hover:bg-muted hover:text-foreground',
          collapsed && 'justify-center px-0',
        )}
        aria-label={collapsed ? 'Развернуть панель' : 'Свернуть панель'}
      >
        {collapsed ? (
          <PanelLeftOpen className="size-4" aria-hidden />
        ) : (
          <PanelLeftClose className="size-4" aria-hidden />
        )}
        {!collapsed && 'Свернуть'}
      </button>
    </div>
  );
}
