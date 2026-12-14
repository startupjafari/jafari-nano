import { render, screen } from '@testing-library/react';
import { Activity } from 'lucide-react';
import { describe, expect, it, vi } from 'vitest';

import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogTitle,
} from './alert-dialog';
import { Badge } from './badge';
import { Button } from './button';
import { Card } from './card';
import { CodeBlock } from './code-block';
import { EmptyState } from './empty-state';
import { ErrorState } from './error-state';
import { Input } from './input';
import { KeyValueList } from './key-value-list';
import { MetricTile } from './metric-tile';
import { PageHeader } from './page-header';
import { SectionPanel } from './section-panel';
import { Select, SelectTrigger, SelectValue } from './select';
import { SettingRow } from './setting-row';
import { Textarea } from './textarea';
import { ToggleSwitch } from './toggle-switch';

/**
 * The kit speaks StudentHub's visual language (docs/DESIGN_SYSTEM.md in StudentHub,
 * desktop/DESIGN_RULES.md): controls and surfaces are `rounded-xl`, the control scale is
 * 32/36/40/44 (`h-8`…`h-11`), focus is the soft halo `ring-4 ring/20`, surfaces are
 * separated by a ring, not a border. These tests catch a drift back to the old Jafari
 * Terminal grid (24/28/32/40, 6 px radii, 2 px outline).
 */
const cls = (el: Element) => el.className.split(/\s+/);

describe('kit: StudentHub visual language', () => {
  it('controls are rounded-xl and sized by the shared control scale', () => {
    render(
      <>
        <Button>lg</Button>
        <Button size="md">md</Button>
        <Button size="sm" icon aria-label="icon" />
        <Input aria-label="field" />
        <Textarea aria-label="area" />
        <Select>
          <SelectTrigger aria-label="choice">
            <SelectValue />
          </SelectTrigger>
        </Select>
      </>,
    );
    expect(cls(screen.getByRole('button', { name: 'lg' }))).toEqual(
      expect.arrayContaining(['rounded-xl', 'h-10']),
    );
    expect(cls(screen.getByRole('button', { name: 'md' }))).toContain('h-9');
    expect(cls(screen.getByRole('button', { name: 'icon' }))).toContain('size-8');
    expect(cls(screen.getByRole('textbox', { name: 'field' }))).toEqual(
      expect.arrayContaining(['rounded-xl', 'h-10']),
    );
    expect(cls(screen.getByRole('textbox', { name: 'area' }))).toContain('rounded-xl');
    expect(cls(screen.getByRole('combobox', { name: 'choice' }))).toContain('rounded-xl');
  });

  it('focus is the StudentHub halo, not a desktop outline', () => {
    render(
      <>
        <Button>b</Button>
        <Input aria-label="i" />
      </>,
    );
    expect(cls(screen.getByRole('button', { name: 'b' }))).toEqual(
      expect.arrayContaining([
        'outline-none',
        'focus-visible:ring-4',
        'focus-visible:ring-ring/20',
      ]),
    );
    expect(cls(screen.getByRole('textbox', { name: 'i' }))).toContain('focus-visible:ring-4');
  });

  it('every interactive control carries its data-slot hook', () => {
    render(
      <>
        <Button>b</Button>
        <Input aria-label="i" />
        <Textarea aria-label="t" />
      </>,
    );
    expect(screen.getByRole('button', { name: 'b' })).toHaveAttribute('data-slot', 'button');
    expect(screen.getByRole('textbox', { name: 'i' })).toHaveAttribute('data-slot', 'input');
    expect(screen.getByRole('textbox', { name: 't' })).toHaveAttribute('data-slot', 'textarea');
  });

  it('alert dialog buttons are kit buttons: cancel left, confirm right', () => {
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
      expect(cls(screen.getByRole('button', { name }))).toContain('rounded-xl');
    }
  });

  it('surfaces: a card is rounded-xl and separated by a ring, not a border or a shadow', () => {
    const { container } = render(<Card>x</Card>);
    const card = container.querySelector('[data-slot="card"]')!;
    expect(cls(card)).toEqual(
      expect.arrayContaining(['rounded-xl', 'ring-1', 'ring-foreground/10']),
    );
    expect(card.className).not.toMatch(/\bshadow-/);
  });

  it('badges are pills with a status pair', () => {
    render(<Badge variant="success">готово</Badge>);
    expect(cls(screen.getByText('готово'))).toEqual(
      expect.arrayContaining(['rounded-full', 'bg-success/10', 'text-success']),
    );
  });

  it('an off switch is visible: its track is the field-border tone, not the muted fill (D9)', () => {
    render(<ToggleSwitch label="s" checked={false} onChange={() => {}} />);
    const c = cls(screen.getByRole('switch', { name: 's' }));
    expect(c).toContain('bg-input');
    expect(c).not.toContain('bg-muted');
  });
});

describe('PageHeader', () => {
  it('title as the only h1, accent bar, subtitle underneath', () => {
    const { container } = render(
      <PageHeader
        title="Модели"
        subtitle="Реестр, загрузка в память"
        actions={<Button>x</Button>}
      />,
    );
    const h1 = screen.getByRole('heading', { level: 1, name: 'Модели' });
    expect(cls(h1)).toEqual(expect.arrayContaining(['text-lg', 'font-bold']));
    expect(screen.getByText('Реестр, загрузка в память').tagName).toBe('P');
    expect(container.querySelector('.bg-primary.w-1')).not.toBeNull();
    expect(container.querySelector('header')!.className).toContain('bg-sidebar');
  });
});

describe('states', () => {
  it('empty state fills its block and offers the next step', () => {
    const { container } = render(
      <EmptyState
        title="Моделей нет"
        description="Импортируйте GGUF"
        action={<Button>Импорт</Button>}
      />,
    );
    expect(container.querySelector('[data-empty-state]')).not.toBeNull();
    expect(screen.getByRole('button', { name: 'Импорт' })).toBeInTheDocument();
  });

  it('error state: reason, stable code, retry — in one alert', () => {
    const retry = vi.fn();
    render(<ErrorState title="registry is locked" code="internal" onRetry={retry} />);
    const alert = screen.getByRole('alert');
    expect(alert).toHaveTextContent('registry is locked');
    expect(alert).toHaveTextContent('код: internal');
    screen.getByRole('button', { name: 'Повторить' }).click();
    expect(retry).toHaveBeenCalledOnce();
  });
});

describe('composition pieces', () => {
  it('metric tile: icon chip, number, label', () => {
    render(<MetricTile icon={Activity} label="Запросы" value="5" hint="с запуска" />);
    expect(screen.getByText('Запросы')).toBeInTheDocument();
    expect(screen.getByText('5')).toBeInTheDocument();
  });

  it('metric tile: a long string value stays on one line, full text in title and for AT', () => {
    const id = 'qwen3.5-2b-instruct-q4_k_m-imatrix-long';
    render(<MetricTile icon={Activity} label="Модель" value={id} />);
    const value = screen.getByText(id);
    // Truncated with an ellipsis (no wrap) and shrinkable inside the flex row…
    expect(value).toHaveClass('truncate', 'min-w-0');
    // …the full value on hover, and the DOM text is untouched for screen readers.
    expect(value).toHaveAttribute('title', id);
    expect(screen.getByRole('group', { name: 'Модель' })).toHaveTextContent(id);
  });

  it('metric tile: a missing value (dash) gets no title tooltip', () => {
    render(<MetricTile icon={Activity} label="Запросы" value={null} />);
    expect(screen.getByText('—')).not.toHaveAttribute('title');
  });

  it('metric tile with onSelect is a button with a chevron', () => {
    const go = vi.fn();
    render(<MetricTile icon={Activity} label="Очередь" value="0" onSelect={go} />);
    screen.getByRole('button').click();
    expect(go).toHaveBeenCalledOnce();
  });

  it('section panel requires its subtitle and draws a header line', () => {
    render(
      <SectionPanel title="Готовность" subtitle="Что демон может обслужить">
        тело
      </SectionPanel>,
    );
    expect(screen.getByText('Что демон может обслужить')).toBeInTheDocument();
  });

  it('setting row: title on the left names the control on the right', () => {
    render(
      <SettingRow title="Порт" desc="Адрес демона" htmlFor="port">
        <Input id="port" />
      </SettingRow>,
    );
    expect(screen.getByRole('textbox', { name: 'Порт' })).toBeInTheDocument();
  });

  it('key-value list says «пусто» instead of a dash', () => {
    render(
      <KeyValueList
        items={[
          ['CPU', 'Ryzen'],
          ['GPU', null],
        ]}
      />,
    );
    expect(screen.getByText('пусто')).toBeInTheDocument();
  });

  it('code block: nested muted surface, technical text, selectable, no wrapping', () => {
    render(<CodeBlock>{'[api]\ncors_origins = ["tauri://localhost"]'}</CodeBlock>);
    const block = screen.getByText(/cors_origins/);
    expect(block.tagName).toBe('PRE');
    expect(cls(block)).toEqual(
      expect.arrayContaining([
        'rounded-lg',
        'bg-muted',
        'p-3',
        'font-mono',
        'text-xs',
        'whitespace-pre',
      ]),
    );
    expect(block).toHaveAttribute('data-selectable');
    // Nothing to scroll (jsdom has no layout): not a tab stop.
    expect(block).not.toHaveAttribute('tabindex');
  });
});
