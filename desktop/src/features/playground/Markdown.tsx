import { memo } from 'react';
import ReactMarkdown, { type Components } from 'react-markdown';
import remarkGfm from 'remark-gfm';

import { Checkbox } from '../../shared/ui/checkbox';
import { CodeBlock } from '../../shared/ui/code-block';
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '../../shared/ui/table';

/*
 * Markdown of a model's answer (headings, lists, emphasis, code, GFM tables and task lists).
 * The answer is untrusted data (it comes from a model):
 * - raw HTML is never rendered (react-markdown escapes it by default; no rehype-raw);
 * - images are not fetched: only their alt text is shown (a remote image would be a request
 *   to an address the model chose);
 * - links are not followable: the text and the address are shown, so a made-up address cannot
 *   navigate the Tauri window or open a page the user did not choose.
 */

const components: Components = {
  h1: ({ children }) => (
    <h3 className="mt-3 mb-1 text-base font-semibold first:mt-0">{children}</h3>
  ),
  h2: ({ children }) => (
    <h3 className="mt-3 mb-1 text-base font-semibold first:mt-0">{children}</h3>
  ),
  h3: ({ children }) => <h4 className="mt-3 mb-1 text-sm font-semibold first:mt-0">{children}</h4>,
  h4: ({ children }) => <h5 className="mt-2 mb-1 text-sm font-semibold first:mt-0">{children}</h5>,
  h5: ({ children }) => <h6 className="mt-2 mb-1 text-sm font-semibold first:mt-0">{children}</h6>,
  h6: ({ children }) => <h6 className="mt-2 mb-1 text-sm font-semibold first:mt-0">{children}</h6>,
  p: ({ children }) => <p className="my-2 first:mt-0 last:mb-0">{children}</p>,
  ul: ({ children, className }) => (
    <ul
      className={
        className?.includes('contains-task-list')
          ? 'my-2 flex list-none flex-col gap-1 pl-1'
          : 'my-2 flex list-disc flex-col gap-1 pl-5'
      }
    >
      {children}
    </ul>
  ),
  ol: ({ children, start }) => (
    <ol start={start} className="my-2 flex list-decimal flex-col gap-1 pl-5">
      {children}
    </ol>
  ),
  li: ({ children }) => <li className="pl-0.5">{children}</li>,
  blockquote: ({ children }) => (
    <blockquote className="my-2 border-l-2 border-foreground/20 pl-3 text-muted-foreground">
      {children}
    </blockquote>
  ),
  hr: () => <hr className="my-3 border-foreground/10" />,
  a: ({ children, href }) => {
    const text = typeof children === 'string' ? children : null;
    return (
      <span data-md-link="">
        <span className="underline decoration-dotted underline-offset-2">{children}</span>
        {href && href !== text && (
          <>
            {' '}
            <span className="font-mono text-xs break-all text-muted-foreground" data-selectable>
              ({href})
            </span>
          </>
        )}
      </span>
    );
  },
  img: ({ alt }) => (alt ? <span className="text-muted-foreground">[{alt}]</span> : null),
  pre: ({ children }) => <>{children}</>,
  code: ({ children, className }) => {
    const text = String(children ?? '');
    // Fenced blocks carry `language-*` or end with a newline; inline code does neither.
    if (className?.startsWith('language-') || text.includes('\n'))
      return <CodeBlock className="my-2 max-h-96">{text.replace(/\n$/, '')}</CodeBlock>;
    return <code className="rounded bg-muted px-1 py-0.5 font-mono text-[0.85em]">{children}</code>;
  },
  table: ({ children }) => (
    <div className="my-2 overflow-x-auto">
      <Table className="text-sm">{children}</Table>
    </div>
  ),
  thead: ({ children }) => <TableHeader>{children}</TableHeader>,
  tbody: ({ children }) => <TableBody>{children}</TableBody>,
  tr: ({ children }) => <TableRow>{children}</TableRow>,
  th: ({ children, style }) => (
    <TableHead style={style} className="font-semibold">
      {children}
    </TableHead>
  ),
  td: ({ children, style }) => (
    <TableCell style={style} className="align-top">
      {children}
    </TableCell>
  ),
  input: ({ checked }) => <Checkbox checked={!!checked} disabled className="mr-1.5 align-middle" />,
};

const remarkPlugins = [remarkGfm];

/** A model's answer as Markdown; memoised so a streamed chunk re-renders only the bubble it is in. */
export const Markdown = memo(function Markdown({ text }: { text: string }) {
  return (
    <div className="min-w-0 break-words" data-markdown="">
      <ReactMarkdown remarkPlugins={remarkPlugins} components={components} skipHtml>
        {text}
      </ReactMarkdown>
    </div>
  );
});
