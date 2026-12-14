import { useEffect, useRef, type ComponentProps } from 'react';

import { cn } from '../lib/utils';

/**
 * Блок кода (дополнение Desktop, DESIGN_RULES.md §6.1, D13): сниппет конфига, команда CLI,
 * журнал демона. В StudentHub такого элемента нет — там нет технического текста, который
 * читают посимвольно; Desktop без него собирал бы `<pre>` на каждом экране заново, и классы
 * расходились (DESIGN_MIGRATION.md §1, П4).
 *
 * Язык — StudentHub: вложенная поверхность `rounded-lg bg-muted` (DS §5.1: вложенное —
 * `rounded-lg`), отступ `p-3` из лестницы, текст — технический (`font-mono text-xs`, D8) и
 * выделяется (`data-selectable`, D3). Строки не переносятся: длинное прокручивается внутри
 * блока, а не ломает команду посреди аргумента. Высоту ограничивает вызывающий экран классом
 * `max-h-*` — тогда блок прокручивается и по вертикали (`sh-scroll` держит место под полосу).
 *
 * Прокручиваемый блок получает фокус (`tabIndex=0`) — только пока ему есть что
 * прокручивать: иначе его не прокрутить с клавиатуры (WCAG 2.1.1, как у `Table scrollBody`).
 * Фокус — ореол кита (`ring-4 ring-ring/20`).
 */
export function CodeBlock({
  className,
  children,
  ...props
}: Omit<ComponentProps<'pre'>, 'children'> & { children: string }) {
  const ref = useRef<HTMLPreElement>(null);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const measure = (): void => {
      const scrollable = el.scrollHeight > el.clientHeight || el.scrollWidth > el.clientWidth;
      if (scrollable) el.tabIndex = 0;
      else el.removeAttribute('tabindex');
    };
    measure();
    if (typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(measure);
    observer.observe(el);
    return () => observer.disconnect();
  }, [children]);
  return (
    <pre
      ref={ref}
      data-slot="code-block"
      data-selectable
      className={cn(
        'sh-scroll overflow-auto rounded-lg bg-muted p-3 font-mono text-xs whitespace-pre text-foreground',
        'outline-none focus-visible:ring-4 focus-visible:ring-ring/20',
        className,
      )}
      {...props}
    >
      {children}
    </pre>
  );
}
