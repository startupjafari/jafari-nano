import { describe, expect, it } from 'vitest';

import { cn } from './utils';

describe('cn', () => {
  // Legacy roles (styles/legacy.css) stay font sizes for twMerge until the last screen moves.
  it('treats the legacy type roles as font sizes, not colours', () => {
    // A role next to a text colour keeps both…
    expect(cn('text-title', 'text-muted-foreground')).toBe('text-title text-muted-foreground');
    expect(cn('text-caption', 'text-destructive')).toBe('text-caption text-destructive');
    // …and a later size, platform or role, replaces it.
    expect(cn('text-body', 'text-xs')).toBe('text-xs');
    expect(cn('text-sm', 'text-caption')).toBe('text-caption');
    expect(cn('text-label', 'text-heading')).toBe('text-heading');
    // A size resets an earlier line height, as in Tailwind.
    expect(cn('leading-tight', 'text-title')).toBe('text-title');
  });

  it('a later class of the same group wins', () => {
    expect(cn('rounded-xl', 'rounded-lg')).toBe('rounded-lg');
    expect(cn('flex-col', 'flex-row')).toBe('flex-row');
  });
});
