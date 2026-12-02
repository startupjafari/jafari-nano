import { cn } from '../lib/utils';

// StudentHub's ToggleSwitch (`widgets/account-settings/ui/account-settings-panels.tsx`):
// an on/off setting that applies immediately. `role="switch"` with `aria-checked`.
// Jafari Terminal: 40×24 — the height scale's smallest step (was 44×24 in StudentHub, then
// 40×20 like the Windows toggle); the 16 px knob sits 4 px in, centred by flex. Focus is
// the desktop ring from styles/desktop.css. The «off» track is `--input` (the field-border
// tone, ≥ 3:1 to the window, WCAG 1.4.11): on `--muted` it was ~1.1:1 in the light theme and
// an off switch could not be told from the background. Hover and press shift the track a step,
// like a button's fill.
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
  /** Accessible name; omit when a `<label htmlFor={id}>` names the switch. */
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
        'relative inline-flex h-6 w-10 shrink-0 items-center rounded-full px-1 outline-none transition-colors focus-visible:ring-4 focus-visible:ring-ring/25 disabled:cursor-not-allowed disabled:opacity-50',
        checked
          ? 'bg-primary hover:bg-primary/90 active:bg-primary/80'
          : 'bg-input hover:bg-input/85 active:bg-input/70',
      )}
    >
      <span
        className={cn(
          'size-4 rounded-full bg-background ring-1 ring-border transition-transform motion-reduce:transition-none',
          checked && 'translate-x-4',
        )}
      />
    </button>
  );
}
