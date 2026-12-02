import * as React from 'react';
import { Tabs as TabsPrimitive } from 'radix-ui';

import { useScrollRow } from '../lib/use-scroll-row';
import { cn } from '../lib/utils';

// Единый Tabs (radix-ui) в визуальном языке StudentHub — том же, что у SegmentedTabs:
// видимая дорожка `bg-muted/50` и «приподнятая» активная вкладка `bg-background`.
// Вариант без дорожки (одна подсветка `bg-primary/10`) пробовали и откатили: на
// поверхности шапки `bg-sidebar` такие табы почти не читались.
// Длинный список вкладок прокручивается. Jafari Terminal: размеры десктопные, без мобильных
// брейкпоинтов (окно не уже 900 px, а `lg:` начинается с 1024 px) — те же, что у
// SegmentedTabs: вкладка высотой токена `--control-md`, дорожка с отступом 4 px и рамкой
// внутренним кольцом — ряд ровно 40 px.
const Tabs = TabsPrimitive.Root;

function TabsList({ className, style, ...props }: React.ComponentProps<typeof TabsPrimitive.List>) {
  // Длинный список вкладок тянется мышью, у краёв затухает и знает, что прокручивается
  // (shared/lib/use-scroll-row).
  const row = useScrollRow<HTMLDivElement>();
  return (
    <TabsPrimitive.List
      data-slot="tabs-list"
      className={cn(
        'inline-flex items-center gap-1 overflow-x-auto rounded-xl bg-muted/50 p-1 text-muted-foreground ring-1 ring-border ring-inset [scrollbar-width:none] [&::-webkit-scrollbar]:hidden',
        row.overflowing && 'cursor-grab',
        row.dragging && 'cursor-grabbing select-none',
        className,
      )}
      style={{ maskImage: row.fadeMask, WebkitMaskImage: row.fadeMask, ...style }}
      {...props}
      ref={row.ref}
    />
  );
}

function TabsTrigger({ className, ...props }: React.ComponentProps<typeof TabsPrimitive.Trigger>) {
  return (
    <TabsPrimitive.Trigger
      data-slot="tabs-trigger"
      className={cn(
        'inline-flex min-h-(--control-md) cursor-pointer items-center justify-center gap-2 rounded-sm px-3 text-label whitespace-nowrap transition-[color,background-color] outline-none select-none hover:text-foreground focus-visible:ring-4 focus-visible:ring-ring/20 disabled:pointer-events-none disabled:opacity-50 data-[state=active]:bg-background data-[state=active]:text-foreground data-[state=active]:shadow-sm',
        className,
      )}
      {...props}
    />
  );
}

function TabsContent({ className, ...props }: React.ComponentProps<typeof TabsPrimitive.Content>) {
  return (
    <TabsPrimitive.Content
      data-slot="tabs-content"
      className={cn('mt-4 outline-none', className)}
      {...props}
    />
  );
}

export { Tabs, TabsList, TabsTrigger, TabsContent };
