import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogTitle,
} from './alert-dialog';
import { Badge } from './badge';
import { Button } from './button';
import { Checkbox } from './checkbox';
import { Input } from './input';
import { PageHeader } from './page-header';
import { Select, SelectTrigger, SelectValue } from './select';
import { Textarea } from './textarea';
import { ToggleSwitch } from './toggle-switch';

/**
 * One visual language for the kit (styles/tokens.css, ADR-0020): controls are rounded
 * as controls (6 px, 4 px for the small size) — never as surfaces (`rounded-xl`, 8 px);
 * text comes from the type roles; every control carries the hook the desktop focus ring
 * (styles/desktop.css) keys on, so no control keeps the kit's web halo.
 */
describe('kit: one visual language', () => {
  it('controls use the control radius, small ones the small radius', () => {
    render(
      <>
        <Button>md</Button>
        <Button size="sm">sm</Button>
        <Button size="sm" icon aria-label="icon" />
        <Input aria-label="field" />
        <Input aria-label="small field" size="sm" />
        <Textarea aria-label="area" />
        <Select>
          <SelectTrigger aria-label="choice">
            <SelectValue />
          </SelectTrigger>
        </Select>
      </>,
    );
    const cls = (el: HTMLElement) => el.className.split(/\s+/);
    expect(cls(screen.getByRole('button', { name: 'md' }))).toContain('rounded-lg');
    expect(cls(screen.getByRole('button', { name: 'sm' }))).toContain('rounded-sm');
    expect(cls(screen.getByRole('button', { name: 'icon' }))).toContain('rounded-sm');
    expect(cls(screen.getByRole('textbox', { name: 'field' }))).toContain('rounded-lg');
    expect(cls(screen.getByRole('textbox', { name: 'small field' }))).toContain('rounded-sm');
    expect(cls(screen.getByRole('textbox', { name: 'area' }))).toContain('rounded-lg');
    expect(cls(screen.getByRole('combobox', { name: 'choice' }))).toContain('rounded-lg');
    for (const el of document.querySelectorAll<HTMLElement>('[data-slot]')) {
      expect(cls(el), el.dataset.slot).not.toContain('rounded-xl');
      // Text from the roles, not raw platform sizes.
      expect(cls(el), el.dataset.slot).not.toContain('text-sm');
    }
  });

  it('every interactive control carries the focus-ring hook', () => {
    render(
      <>
        <Button>b</Button>
        <Input aria-label="i" />
        <Textarea aria-label="t" />
        <Checkbox aria-label="c" />
        <ToggleSwitch label="s" checked={false} onChange={() => {}} />
      </>,
    );
    expect(screen.getByRole('button', { name: 'b' })).toHaveAttribute('data-slot', 'button');
    expect(screen.getByRole('textbox', { name: 'i' })).toHaveAttribute('data-slot', 'input');
    expect(screen.getByRole('textbox', { name: 't' })).toHaveAttribute('data-slot', 'textarea');
    expect(screen.getByRole('checkbox', { name: 'c' })).toHaveAttribute('data-slot', 'checkbox');
    expect(screen.getByRole('switch', { name: 's' })).toBeInTheDocument();
  });

  it('confirm buttons are kit buttons too: same ring hook, same size as dialog buttons', () => {
    render(
      <AlertDialog open>
        <AlertDialogContent>
          <AlertDialogTitle>Удалить?</AlertDialogTitle>
          <AlertDialogCancel>Отмена</AlertDialogCancel>
          <AlertDialogAction>Удалить</AlertDialogAction>
        </AlertDialogContent>
      </AlertDialog>,
    );
    for (const name of ['Отмена', 'Удалить']) {
      const b = screen.getByRole('button', { name });
      expect(b).toHaveAttribute('data-slot', 'button');
      expect(b.className).toContain('h-(--control-md)');
    }
  });

  it('an off switch is visible: its track is the field-border tone, not the muted fill', () => {
    render(<ToggleSwitch label="s" checked={false} onChange={() => {}} />);
    const cls = screen.getByRole('switch', { name: 's' }).className.split(/\s+/);
    expect(cls).toContain('bg-input');
    expect(cls).not.toContain('bg-muted');
  });

  it('badges are chips: control-scale height, small radius, caption text', () => {
    render(<Badge>новый</Badge>);
    const cls = screen.getByText('новый').className.split(/\s+/);
    expect(cls).toEqual(expect.arrayContaining(['h-(--h-xs)', 'rounded-sm', 'text-caption']));
    expect(cls).not.toContain('rounded-full');
  });
});

describe('PageHeader', () => {
  it('title and subtitle on one baseline, full line heights, no squeezed leading', () => {
    render(<PageHeader title="Туннели" subtitle="Перенаправление портов через SSH" />);
    const h1 = screen.getByRole('heading', { level: 1, name: 'Туннели' });
    expect(h1.className).toContain('text-title');
    expect(h1.className).not.toMatch(/leading-(tight|none)/);
    const sub = screen.getByText('Перенаправление портов через SSH');
    expect(sub.className).toContain('text-caption');
    expect(h1.parentElement).toBe(sub.parentElement);
    expect(h1.parentElement!.className).toContain('items-baseline');
  });

  it('a title cut by an ellipsis shows its full text on hover', () => {
    render(<PageHeader title="Очень длинное имя группы серверов" />);
    const h1 = screen.getByRole('heading', { level: 1 });
    expect(h1).not.toHaveAttribute('title');
    Object.defineProperty(h1, 'scrollWidth', { value: 400 });
    Object.defineProperty(h1, 'clientWidth', { value: 100 });
    fireEvent.mouseEnter(h1);
    expect(h1).toHaveAttribute('title', 'Очень длинное имя группы серверов');
  });
});
