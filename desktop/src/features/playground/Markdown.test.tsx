import { render } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import { Markdown } from './Markdown';

function md(text: string): HTMLElement {
  const { container } = render(<Markdown text={text} />);
  return container.querySelector<HTMLElement>('[data-markdown]')!;
}

describe('Markdown of an answer', () => {
  it('renders headings, emphasis, lists, inline and fenced code', () => {
    const el = md(
      '### Возможности\n\n* **Текст**: пишу\n* `код`\n\n1. один\n2. два\n\n```python\nprint(1)\n```',
    );
    expect(el.querySelector('h4')).toHaveTextContent('Возможности');
    expect(el.querySelector('strong')).toHaveTextContent('Текст');
    expect(el.querySelectorAll('ul > li')).toHaveLength(2);
    expect(el.querySelectorAll('ol > li')).toHaveLength(2);
    expect(el.querySelector('li code')).toHaveTextContent('код');
    expect(el.querySelector('pre')).toHaveTextContent('print(1)');
    expect(el).not.toHaveTextContent('**');
    expect(el).not.toHaveTextContent('###');
  });

  it('renders GFM tables and task lists', () => {
    const el = md('| a | b |\n|---|---|\n| 1 | 2 |\n\n- [x] готово\n- [ ] нет');
    expect(el.querySelectorAll('td')).toHaveLength(2);
    const boxes = el.querySelectorAll('[role="checkbox"]');
    expect([...boxes].map((b) => b.getAttribute('aria-checked'))).toEqual(['true', 'false']);
  });

  it('never renders raw HTML, fetches no image and follows no link', () => {
    const el = md(
      '<script>alert(1)</script><b onclick="x()">жирный</b>\n\n![схема](http://evil.example/x.png)\n\n[сайт](http://evil.example/login)',
    );
    expect(el.querySelector('script, b, img, a')).toBeNull();
    expect(el).toHaveTextContent('[схема]');
    const link = el.querySelector('[data-md-link]');
    expect(link).toHaveTextContent('сайт (http://evil.example/login)');
  });
});
