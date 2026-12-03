import * as React from 'react';
import { cva, type VariantProps } from 'class-variance-authority';
import { Slot } from 'radix-ui';
import { Loader2 } from 'lucide-react';

import { cn } from '../lib/utils';
import { CONTROL_SIZE, CONTROL_SQUARE, type ControlSize } from './control-size';

// Кастомная современная кнопка (не дефолт shadcn): скругление контрола, фокус-кольцо.
//
// Jafari Terminal: десктопный слой (styles/desktop.css) заменяет веб-привычки кита — ореол фокуса
// `ring-4` становится чётким кольцом 2 px, курсор-рука — стрелкой, высоты берутся из
// токенов плотности (control-size.ts). Сдвиг кнопки при нажатии (`active:translate-y-px`)
// убран: в настольных системах кнопка на нажатие меняет цвет, а не «проседает», — у каждого
// варианта три состояния заливки: наведение, нажатие (`active:`), недоступна (50 %).
// Скругление — `rounded-lg` (= `--r-md`, 6 px, контрол; tokens.css), у размера `sm` — 4 px;
// `rounded-xl` в Jafari Terminal — уже поверхность (8 px).
const buttonVariants = cva(
  "inline-flex shrink-0 cursor-pointer items-center justify-center gap-2 rounded-lg font-medium whitespace-nowrap transition-[color,background-color,border-color,box-shadow,opacity] duration-150 outline-none select-none focus-visible:ring-4 focus-visible:ring-ring/20 disabled:pointer-events-none disabled:cursor-not-allowed disabled:opacity-50 aria-invalid:ring-destructive/20 [&_svg]:pointer-events-none [&_svg]:shrink-0 [&_svg:not([class*='size-'])]:size-4",
  {
    variants: {
      variant: {
        default: 'bg-primary text-primary-foreground hover:bg-primary/90 active:bg-primary/80',
        outline:
          'border border-input bg-background hover:border-ring/50 hover:bg-muted hover:text-foreground active:bg-foreground/15 aria-expanded:bg-muted dark:bg-input/30 dark:hover:bg-input/50 dark:active:bg-input/70',
        secondary:
          'bg-secondary text-secondary-foreground hover:bg-secondary/80 active:bg-foreground/15',
        ghost:
          'hover:bg-muted hover:text-foreground active:bg-foreground/15 aria-expanded:bg-muted',
        destructive:
          'bg-destructive/10 text-destructive hover:bg-destructive/20 active:bg-destructive/30 focus-visible:ring-destructive/20',
        link: 'text-primary underline-offset-4 transition-colors hover:text-primary/70 hover:underline',
      },
      // Высота — из общей шкалы контролов (control-size.ts): ровно четыре размера,
      // те же высоты у поля, селекта и датапикера. Иконочная кнопка — тот же размер,
      // но квадратом: prop `icon`.
      size: CONTROL_SIZE,
    },
    defaultVariants: {
      variant: 'default',
      size: 'lg',
    },
  },
);

function Button({
  className,
  variant = 'default',
  size = 'lg',
  icon = false,
  asChild = false,
  loading = false,
  disabled,
  children,
  ...props
}: React.ComponentProps<'button'> &
  Omit<VariantProps<typeof buttonVariants>, 'size'> & {
    size?: ControlSize;
    // Кнопка-иконка: квадрат по высоте выбранного размера, без горизонтальных отступов.
    icon?: boolean;
    asChild?: boolean;
    // Состояние обработки запроса: кнопка приглушённо-серая + Loader по центру (без текста).
    loading?: boolean;
  }) {
  const Comp = asChild ? Slot.Root : 'button';
  // loading несовместим с asChild (Slot ждёт один дочерний элемент) — там игнорируем.
  const isLoading = loading && !asChild;

  return (
    <Comp
      data-slot="button"
      className={cn(
        buttonVariants({ variant, size }),
        icon && CONTROL_SQUARE[size],
        isLoading &&
          'pointer-events-none bg-muted text-muted-foreground hover:bg-muted disabled:opacity-70',
        className,
      )}
      disabled={asChild ? undefined : disabled || isLoading}
      aria-busy={isLoading || undefined}
      {...props}
    >
      {isLoading ? (
        // Ширину держит исходное содержимое: иначе кнопка схлопывается до кружка
        // и ряд кнопок дёргается на время запроса.
        <span className="grid place-items-center">
          <span className="invisible col-start-1 row-start-1 inline-flex items-center gap-2">
            {children}
          </span>
          <Loader2 className="col-start-1 row-start-1 size-4 animate-spin" aria-hidden />
        </span>
      ) : (
        children
      )}
    </Comp>
  );
}

export { Button, buttonVariants };
