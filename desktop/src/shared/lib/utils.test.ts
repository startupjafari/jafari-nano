import { describe, expect, it } from 'vitest';

import { cn, titleIfTruncated } from './utils';

describe('cn', () => {
  it('treats the type roles as font sizes, not colours', () => {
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

  it('a later radius wins (the size scale overrides the base class)', () => {
    expect(cn('rounded-lg', 'rounded-sm')).toBe('rounded-sm');
  });
});

describe('titleIfTruncated', () => {
  const el = (scroll: number, client: number, text = 'Очень длинный заголовок') => {
    const node = document.createElement('h1');
    node.textContent = text;
    Object.defineProperty(node, 'scrollWidth', { value: scroll });
    Object.defineProperty(node, 'clientWidth', { value: client });
    return node;
  };

  it('shows the full text only when it is cut', () => {
    const cut = el(300, 120);
    titleIfTruncated({ currentTarget: cut });
    expect(cut.title).toBe('Очень длинный заголовок');

    const whole = el(120, 120);
    whole.title = 'старое';
    titleIfTruncated({ currentTarget: whole });
    expect(whole.hasAttribute('title')).toBe(false);
  });
});
