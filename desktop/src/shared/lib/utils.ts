import { clsx, type ClassValue } from 'clsx';
import { extendTailwindMerge } from 'tailwind-merge';

/**
 * `cn()` StudentHub (clsx + tailwind-merge).
 *
 * ВРЕМЕННО: twMerge знает старые типографские роли из styles/legacy.css (`text-title`,
 * `text-body`…) — без этого он счёл бы `text-title` цветом текста и `cn('text-title',
 * 'text-muted-foreground')` выбросил бы размер. Уходит вместе с legacy.css.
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
