import { clsx, type ClassValue } from 'clsx';
import { extendTailwindMerge } from 'tailwind-merge';

/**
 * twMerge, знающий типографские роли из styles/tokens.css (`text-title`, `text-body`…).
 * Без этого он счёл бы `text-title` цветом текста: `cn('text-title', 'text-muted-foreground')`
 * выбросил бы размер, а `cn('text-body', 'text-xs')` оставил бы оба кегля.
 */
const twMerge = extendTailwindMerge({
  extend: {
    theme: {
      text: ['title', 'heading', 'body', 'label', 'caption', 'mono', 'display'],
    },
  },
});

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

/**
 * Обработчик `onMouseEnter` для строки с `truncate`: полный текст во всплывающей
 * подсказке, но только когда строка действительно обрезана многоточием, — у целиком
 * видимого заголовка подсказка с тем же текстом была бы шумом.
 */
export function titleIfTruncated(e: { currentTarget: HTMLElement }) {
  const el = e.currentTarget;
  if (el.scrollWidth > el.clientWidth) el.title = el.textContent ?? '';
  else el.removeAttribute('title');
}
