import { useEffect, useRef, type ReactNode } from 'react';
import type { LucideIcon } from 'lucide-react';
import { useScrollRow } from '../lib/use-scroll-row';
import { cn } from '../lib/utils';

// Переключатель разделов страницы для шапки (PageHeader). Раньше каждый экран
// собирал такие табы вручную: контейнер `bg-muted/50` + активная вкладка сплошным
// `bg-primary` — тяжёлый синий блок внутри шапки. Здесь единый компонент в том же
// визуальном языке, что пункты сайдбара: подсветка активного `bg-primary/10 text-primary`,
// неактивные — приглушённые, без обводки-контейнера.
//
// Ряд, который не влез, становится дорожкой с прокруткой: тянется мышью и крутится колесом
// (`useScrollRow`), у краёв затухание «есть ещё», активный таб сам подъезжает в видимую
// зону после смены значения.

export interface SegmentedTabItem<T extends string> {
  value: T;
  label: ReactNode;
  /** Счётчик справа от подписи (например число новых жалоб). 0 не показывается. */
  count?: number;
  /**
   * Тон счётчика. Без него — прежний нейтральный (в активной вкладке — оттенок акцента).
   * `accent` — сплошной акцент: «здесь ждут ответа» (папки чатов, как в Telegram);
   * `muted` — сплошной серый: непрочитанное есть, но всё оно в заглушённых чатах.
   */
  countTone?: 'accent' | 'muted';
  icon?: LucideIcon;
}

export interface SegmentedTabsProps<T extends string> {
  items: readonly SegmentedTabItem<T>[];
  value: T;
  onChange: (value: T) => void;
  /** Доступное имя группы переключателей. */
  'aria-label'?: string;
  /**
   * Не действует. В StudentHub ряд сворачивался в селектор на экране уже 400 px; окно
   * Jafari Terminal не уже 900 px, и сворачивание убрано. Проп оставлен для совместимости вызовов.
   * @deprecated
   */
  collapsible?: boolean;
  /**
   * Плотный ряд: на шкалу ниже по высоте (`--control-sm` вместо `--control-md`). Для рядов,
   * которые стоят не в шапке страницы, а полосой над списком: там таб соседствует со
   * строками списка.
   */
  compact?: boolean;
  /**
   * Правый клик (и клавиша «контекстное меню») по вкладке. Ряд сам меню не рисует — он
   * только сообщает, по какой вкладке нажали: содержимое меню зависит от того, что за ряд,
   * а разбирать это внутри общего компонента значило бы тянуть в него чужие домены.
   */
  onItemContextMenu?: (value: T, event: React.MouseEvent<HTMLElement>) => void;
  /**
   * Вкладки делят ширину ряда поровну — переключатель внутри окна (друзья и заявки), где
   * ряд стоит во всю ширину: пункты одной ширины, и активная подложка не прыгает по длине
   * подписи при переключении.
   */
  stretch?: boolean;
  className?: string;
}

export function SegmentedTabs<T extends string>({
  items,
  value,
  onChange,
  'aria-label': ariaLabel,
  compact = false,
  onItemContextMenu,
  stretch = false,
  className,
}: SegmentedTabsProps<T>) {
  const row = useScrollRow<HTMLDivElement>();
  const { reveal } = row;
  const activeRef = useRef<HTMLButtonElement | null>(null);

  // Активный раздел не остаётся за обрезом: после смены значения дорожка подвозит его
  // в видимую зону.
  useEffect(() => {
    reveal(activeRef.current);
  }, [value, reveal]);

  function countPill(isActive: boolean, tone?: SegmentedTabItem<T>['countTone']): string {
    return cn(
      'shrink-0 rounded-sm px-2 text-center text-caption font-semibold tabular-nums',
      tone === 'accent'
        ? 'bg-primary text-primary-foreground'
        : tone === 'muted'
          ? 'bg-muted-foreground text-background'
          : isActive
            ? 'bg-primary/15 text-primary'
            : 'bg-foreground/10 text-muted-foreground',
    );
  }

  return (
    <div
      ref={row.ref}
      role="group"
      aria-label={ariaLabel}
      // Список может не влезть в узкое окно — прокрутка без видимой полосы, зато с
      // затуханием у краёв и перетаскиванием (см. useScrollRow).
      className={cn(
        'flex min-w-0 max-w-full items-center gap-1 overflow-x-auto rounded-xl bg-muted/50',
        // Jafari Terminal: дорожка 4 px, рамка — внутреннее кольцо (места не занимает): ряд
        // ровно по шкале высот — 40 px, `compact` — 32 px. Плашки — 8 − 4 = 4 px скругления.
        'p-1 ring-1 ring-border ring-inset',
        stretch && 'w-full',
        '[scrollbar-width:none] [&::-webkit-scrollbar]:hidden',
        row.overflowing && 'cursor-grab',
        row.dragging && 'cursor-grabbing select-none',
        className,
      )}
      style={{ maskImage: row.fadeMask, WebkitMaskImage: row.fadeMask }}
    >
      {items.map((item) => {
        const isActive = item.value === value;
        const Icon = item.icon;
        return (
          <button
            key={item.value}
            ref={isActive ? activeRef : undefined}
            type="button"
            // aria-pressed, а не role="tab": это фильтр-переключатель, а связанной
            // tabpanel-области с id здесь нет — неполная tab-семантика хуже честной кнопки.
            aria-pressed={isActive}
            onClick={() => onChange(item.value)}
            onContextMenu={onItemContextMenu ? (e) => onItemContextMenu(item.value, e) : undefined}
            className={cn(
              // Высота — шкала: `--control-md` (32 px), `compact` — `--control-sm` (24 px);
              // «обычная» плотность поднимает их на шаг.
              'flex shrink-0 cursor-pointer items-center gap-2 rounded-sm text-label whitespace-nowrap transition-colors outline-none focus-visible:ring-4 focus-visible:ring-ring/20',
              compact ? 'min-h-(--control-sm) px-2' : 'min-h-(--control-md) px-3',
              stretch && 'flex-1 justify-center',
              isActive
                ? 'bg-background text-foreground shadow-sm'
                : 'text-muted-foreground hover:text-foreground',
            )}
          >
            {Icon && <Icon className="size-4 shrink-0" aria-hidden />}
            {item.label}
            {!!item.count && (
              <span className={countPill(isActive, item.countTone)}>
                {item.count > 99 ? '99+' : item.count}
              </span>
            )}
          </button>
        );
      })}
    </div>
  );
}
