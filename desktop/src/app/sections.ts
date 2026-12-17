import {
  Activity,
  BookOpen,
  Brain,
  Combine,
  Cpu,
  Download,
  Gauge,
  KeyRound,
  Layers,
  MessageSquare,
  Route,
  Search,
  Server,
  Settings,
  Sparkles,
  type LucideIcon,
} from 'lucide-react';

import { translator, useT } from '../shared/lib/i18n';
import { appMessages } from './messages';

/**
 * Sections of the sidebar, in order: the eleven of ТЗ-2 §10 plus the platform sections of
 * ТЗ-3 §21 (Model Hub, Downloads, Optimization, Fusion). Titles and subtitles live in
 * `app/messages.ts` under `section.<id>.title|subtitle` (three languages).
 *
 * ТЗ-3 also lists "Agents": the daemon has no agents backend, so there is no section for it.
 */
export const SECTIONS = [
  { id: 'dashboard', icon: Gauge },
  { id: 'playground', icon: MessageSquare },
  { id: 'models', icon: Layers },
  { id: 'hub', icon: Search },
  { id: 'downloads', icon: Download },
  { id: 'optimization', icon: Sparkles },
  { id: 'fusion', icon: Combine },
  { id: 'runtimes', icon: Server },
  { id: 'hardware', icon: Cpu },
  { id: 'benchmark', icon: Activity },
  { id: 'knowledge', icon: BookOpen },
  { id: 'memory', icon: Brain },
  { id: 'router', icon: Route },
  { id: 'api', icon: KeyRound },
  { id: 'settings', icon: Settings },
] as const satisfies readonly { id: string; icon: LucideIcon }[];

export type SectionId = (typeof SECTIONS)[number]['id'];

export function sectionById(id: SectionId) {
  return SECTIONS.find((s) => s.id === id) ?? SECTIONS[0];
}

export function isSectionId(v: unknown): v is SectionId {
  return typeof v === 'string' && SECTIONS.some((s) => s.id === v);
}

/** Title of a section in the current language (outside React). */
export function sectionTitle(id: SectionId): string {
  return translator(appMessages)(`section.${id}.title`);
}

/** `{ title, subtitle }` of a section in the current language. */
export function useSectionText() {
  const t = useT(appMessages);
  return (id: SectionId) => ({
    title: t(`section.${id}.title`),
    subtitle: t(`section.${id}.subtitle`),
  });
}
