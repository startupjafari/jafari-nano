import type { ReactNode } from 'react';

import { sectionById, type SectionId } from '../app/sections';
import { cn } from '../shared/lib/utils';
import { PageHeader } from '../shared/ui/page-header';

/**
 * A section page: the kit's header strip (40 px, `bg-sidebar`, bottom line) and a
 * scrolling body on a 12-column grid, at most `--page-max` wide and centred. Card spans
 * follow the page's own width (container queries), not the window's, so the layout
 * holds from 900 px windows to wide screens.
 */
export function Page({
  id,
  actions,
  children,
  className,
}: {
  id: SectionId;
  actions?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  const s = sectionById(id);
  return (
    <div className="flex min-h-0 flex-1 flex-col" data-page={id}>
      <PageHeader
        title={s.label}
        subtitle={s.subtitle}
        actions={actions}
        bleed={false}
        className="min-h-(--header-height) shrink-0"
      />
      <div className="sh-page-fill flex min-h-0 flex-1 flex-col overflow-y-auto p-(--content-pad)">
        <div
          className={cn(
            '@container mx-auto grid w-full max-w-(--page-max) grid-cols-12 content-start gap-(--gap)',
            className,
          )}
        >
          {children}
        </div>
      </div>
    </div>
  );
}

/** Column spans for the page grid (container-query based). */
export const SPAN = {
  full: 'col-span-12',
  half: 'col-span-12 @min-[760px]:col-span-6',
  third: 'col-span-12 @min-[760px]:col-span-6 @min-[1040px]:col-span-4',
  quarter: 'col-span-6 @min-[760px]:col-span-3',
  twoThirds: 'col-span-12 @min-[1040px]:col-span-8',
} as const;
