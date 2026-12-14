import { describe, expect, it } from 'vitest';

import { cn } from './utils';

describe('cn', () => {
  it('a later class of the same group wins', () => {
    expect(cn('rounded-xl', 'rounded-lg')).toBe('rounded-lg');
    expect(cn('flex-col', 'flex-row')).toBe('flex-row');
  });
});
