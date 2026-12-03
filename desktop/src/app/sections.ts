import {
  Activity,
  BookOpen,
  Brain,
  Cpu,
  Gauge,
  KeyRound,
  Layers,
  MessageSquare,
  Route,
  Server,
  Settings,
  type LucideIcon,
} from 'lucide-react';

/** The eleven sections of ТЗ-2 §10, in the order of the sidebar. */
export const SECTIONS = [
  { id: 'dashboard', label: 'Обзор', icon: Gauge, subtitle: 'Состояние движка и нагрузка' },
  {
    id: 'playground',
    label: 'Playground',
    icon: MessageSquare,
    subtitle: 'Чат с потоковым ответом и объяснением маршрута',
  },
  {
    id: 'models',
    label: 'Модели',
    icon: Layers,
    subtitle: 'Реестр, загрузка в память, совместимость',
  },
  {
    id: 'runtimes',
    label: 'Рантаймы',
    icon: Server,
    subtitle: 'Сборки llama.cpp, супервизор, очередь',
  },
  {
    id: 'hardware',
    label: 'Оборудование',
    icon: Cpu,
    subtitle: 'CPU, память, GPU и лимиты процесса',
  },
  {
    id: 'benchmark',
    label: 'Бенчмарк',
    icon: Activity,
    subtitle: 'Запуск, история, сравнение, экспорт',
  },
  {
    id: 'knowledge',
    label: 'Знания',
    icon: BookOpen,
    subtitle: 'Документы, коллекции, индексация, поиск',
  },
  { id: 'memory', label: 'Память', icon: Brain, subtitle: 'Сессии, факты и кэши' },
  { id: 'router', label: 'Маршрутизатор', icon: Route, subtitle: 'Решения, маршруты, эскалации' },
  {
    id: 'api',
    label: 'API',
    icon: KeyRound,
    subtitle: 'Сервер, адрес, ключи, лимиты, документация',
  },
  {
    id: 'settings',
    label: 'Настройки',
    icon: Settings,
    subtitle: 'Действующая конфигурация и настройки Desktop',
  },
] as const satisfies readonly { id: string; label: string; icon: LucideIcon; subtitle: string }[];

export type SectionId = (typeof SECTIONS)[number]['id'];

export function sectionById(id: SectionId) {
  return SECTIONS.find((s) => s.id === id) ?? SECTIONS[0];
}

export function isSectionId(v: unknown): v is SectionId {
  return typeof v === 'string' && SECTIONS.some((s) => s.id === v);
}
