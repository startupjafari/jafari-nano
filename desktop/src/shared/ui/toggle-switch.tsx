import { cn } from '../lib/utils';

// StudentHub `ToggleSwitch` (widgets/account-settings/ui/account-settings-panels.tsx; в
// StudentHub приватный — DESIGN_SYSTEM §9 «Чего в системе нет» называет его первым кандидатом
// на подъём в shared/ui). Desktop поднял его в кит: настроек-переключателей здесь много.
//
// Геометрия и фокус — как в оригинале: 44×24, бегунок 20 px, ореол `ring-4 ring/25`.
// Одно исправление (DESIGN_RULES.md, отклонение D9): «выключенный» трек — `bg-input`, а не
// `bg-muted`. На `--muted` в светлой теме контраст трека к окну ~1.1:1 (WCAG 1.4.11 требует
// 3:1 для границы контрола), и выключенный переключатель не отличался от фона.
// `id` + внешний `<Label htmlFor>` — альтернатива `label` для видимой подписи.
export function ToggleSwitch({
  checked,
  onChange,
  disabled,
  label,
  id,
}: {
  checked: boolean;
  onChange: (value: boolean) => void;
  disabled?: boolean;
  /** Доступное имя; не нужно, если переключатель назван `<Label htmlFor={id}>`. */
  label?: string;
  id?: string;
}) {
  return (
    <button
      type="button"
      role="switch"
      id={id}
      aria-checked={checked}
      aria-label={label}
      disabled={disabled}
      onClick={() => onChange(!checked)}
      className={cn(
        'relative h-6 w-11 shrink-0 rounded-full outline-none transition-colors focus-visible:ring-4 focus-visible:ring-ring/25 disabled:cursor-not-allowed disabled:opacity-50',
        checked ? 'bg-primary' : 'bg-input',
      )}
    >
      <span
        className={cn(
          'absolute top-0.5 left-0.5 size-5 rounded-full bg-background ring-1 ring-border transition-transform motion-reduce:transition-none',
          checked && 'translate-x-5',
        )}
      />
    </button>
  );
}
