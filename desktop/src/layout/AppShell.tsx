import { useEffect, useRef, type ReactNode } from 'react';
import { PanelLeftClose, PanelLeftOpen, Plug, Sparkles } from 'lucide-react';

import { appMessages } from '../app/messages';
import { SECTIONS, useSectionText } from '../app/sections';
import { useUi } from '../app/ui-store';
import { useConnection } from '../daemon/store';
import { useT } from '../shared/lib/i18n';
import { cn } from '../shared/lib/utils';
import { Button } from '../shared/ui/button';
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from '../shared/ui/tooltip';

/**
 * Оболочка окна — оболочка StudentHub на ширине `lg+` (widgets/app-shell: `AppShell` +
 * `AppSidebar`, DESIGN_SYSTEM §11):
 *
 * - фон приложения `bg-muted/30` (уровень 0, §5.2), сайдбар `bg-sidebar` + `border-r`
 *   (уровень 1, одна плоскость с шапкой страницы);
 * - шапка сайдбара `h-16 px-6`: знак продукта `size-6 text-primary` и имя `text-lg font-bold`;
 * - пункт навигации `rounded-xl px-3 py-2.5 text-sm font-medium`, иконка `size-5`; активный —
 *   `bg-primary/10 text-primary`, остальные — `text-muted-foreground hover:bg-muted`;
 * - низ сайдбара — полоса под `border-t` (в StudentHub там профиль; здесь — связь с демоном);
 * - `main` — прокручиваемая область `p-4 md:p-6` с `sh-scroll sh-page-fill`; шапка страницы
 *   (`PageHeader`) гасит эти отступы сама.
 *
 * Отклонение D1 (DESIGN_RULES.md §10): нижней навигации и мобильной раскладки нет — это окно
 * настольного приложения; сайдбар зато сворачивается в полосу иконок с подсказками (место
 * под широкие таблицы), состояние запоминается.
 */
export function AppShell({ children }: { children: ReactNode }) {
  const section = useUi((s) => s.section);
  const go = useUi((s) => s.go);
  const collapsed = useUi((s) => s.sidebarCollapsed);
  const toggle = useUi((s) => s.toggleSidebar);
  const t = useT(appMessages);
  const text = useSectionText();
  const main = useRef<HTMLElement>(null);
  const first = useRef(true);

  // Смена раздела переводит фокус клавиатуры в начало содержимого и прокрутку — наверх.
  useEffect(() => {
    if (first.current) {
      first.current = false;
      return;
    }
    main.current?.scrollTo({ top: 0 });
    if (!main.current?.contains(document.activeElement)) main.current?.focus();
  }, [section]);

  return (
    <TooltipProvider delayDuration={300}>
      <div className="flex h-full w-full overflow-hidden bg-muted/30">
        <aside
          aria-label={t('sections')}
          data-collapsed={collapsed || undefined}
          className={cn(
            'flex shrink-0 flex-col border-r border-border bg-sidebar',
            collapsed ? 'w-17' : 'w-72',
          )}
        >
          <div className={cn('flex h-16 shrink-0 items-center gap-2', collapsed ? 'px-5' : 'px-6')}>
            <Sparkles className="size-6 shrink-0 text-primary" aria-hidden />
            {!collapsed && (
              <span className="truncate text-lg leading-none font-bold">Jafari Nano</span>
            )}
          </div>
          <nav className="flex min-h-0 flex-1 flex-col gap-1 overflow-y-auto px-3 py-2">
            {SECTIONS.map((s) => {
              const active = s.id === section;
              const Icon = s.icon;
              const label = text(s.id).title;
              const item = (
                <button
                  key={s.id}
                  type="button"
                  aria-current={active ? 'page' : undefined}
                  aria-label={collapsed ? label : undefined}
                  onClick={() => go(s.id)}
                  className={cn(
                    'flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-left text-sm font-medium outline-none focus-visible:ring-2 focus-visible:ring-ring/40',
                    active
                      ? 'bg-primary/10 text-primary'
                      : 'text-muted-foreground hover:bg-muted hover:text-foreground',
                  )}
                >
                  <Icon className="size-5 shrink-0" aria-hidden />
                  {!collapsed && <span className="min-w-0 flex-1 truncate">{label}</span>}
                </button>
              );
              return collapsed ? (
                <Tooltip key={s.id}>
                  <TooltipTrigger asChild>{item}</TooltipTrigger>
                  <TooltipContent side="right">{label}</TooltipContent>
                </Tooltip>
              ) : (
                item
              );
            })}
          </nav>
          <ConnectionFooter collapsed={collapsed} onToggle={toggle} />
        </aside>
        <main
          ref={main}
          tabIndex={-1}
          className="sh-scroll sh-page-fill flex min-h-0 min-w-0 flex-1 flex-col overflow-y-auto overscroll-contain p-4 md:p-6"
        >
          {children}
        </main>
      </div>
    </TooltipProvider>
  );
}

/**
 * Низ сайдбара — место профиля в StudentHub: «аватар» (здесь — состояние связи в круге
 * статусного тона), две строки текста и иконочная кнопка справа. Статус — цвет И текст (§1 п. 5).
 * Нажатие ведёт в раздел API (адрес, ключи, CORS).
 */
function ConnectionFooter({ collapsed, onToggle }: { collapsed: boolean; onToggle: () => void }) {
  const phase = useConnection((s) => s.phase);
  const baseUrl = useConnection((s) => s.baseUrl);
  const owner = useConnection((s) => s.daemon?.owner ?? null);
  const version = useConnection((s) => s.health?.version ?? null);
  const section = useUi((s) => s.section);
  const go = useUi((s) => s.go);
  const mode = useConnection((s) => s.mode);
  const t = useT(appMessages);
  const tone =
    phase === 'connected'
      ? 'bg-success/10 text-success'
      : phase === 'offline'
        ? 'bg-destructive/10 text-destructive'
        : 'bg-warning/15 text-warning';
  const text =
    phase === 'connected'
      ? t('conn.connected')
      : phase === 'offline'
        ? t('conn.offline')
        : phase === 'starting'
          ? t('conn.starting')
          : t('conn.connecting');
  const host = baseUrl.replace(/^https?:\/\//, '');
  const toggleLabel = collapsed ? t('expand') : t('collapse');
  const toggleButton = (
    <Button variant="ghost" size="sm" icon onClick={onToggle} aria-label={toggleLabel}>
      {collapsed ? <PanelLeftOpen aria-hidden /> : <PanelLeftClose aria-hidden />}
    </Button>
  );
  return (
    <div className="border-t border-border">
      <div
        className={cn(
          'flex items-center gap-3 py-3',
          collapsed ? 'flex-col px-3' : 'px-4',
          section === 'api' ? 'bg-primary/10' : 'hover:bg-muted',
        )}
      >
        <button
          type="button"
          onClick={() => go('api')}
          className="flex min-w-0 flex-1 items-center gap-3 rounded-lg text-left outline-none focus-visible:ring-2 focus-visible:ring-ring/40"
          aria-label={t('conn.aria', { status: text, host })}
          data-phase={phase}
        >
          <span
            className={cn('flex size-9 shrink-0 items-center justify-center rounded-full', tone)}
          >
            <Plug className="size-5" aria-hidden />
          </span>
          {!collapsed && (
            <span className="min-w-0 flex-1">
              <span className="block truncate text-sm font-medium">
                {text}
                {version ? ` · v${version}` : ''}
              </span>
              <span className="block truncate font-mono text-xs text-muted-foreground">
                {host}
                {owner === 'sidecar' ? ' · sidecar' : ''}
                {mode === 'web' ? ` · ${t('conn.web')}` : ''}
              </span>
            </span>
          )}
        </button>
        {collapsed ? (
          <Tooltip>
            <TooltipTrigger asChild>{toggleButton}</TooltipTrigger>
            <TooltipContent side="right">{toggleLabel}</TooltipContent>
          </Tooltip>
        ) : (
          toggleButton
        )}
      </div>
    </div>
  );
}
