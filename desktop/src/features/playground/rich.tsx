import { Fragment, type ReactNode } from 'react';

/**
 * Put React nodes into a translated string: `t(key, textVars)` leaves the placeholders it was
 * not given (`{by}`) as they are, and this replaces them with nodes (a `<code>`, a bold class
 * name) — the translation keeps its own word order, the markup stays in the component.
 */
export function withNodes(text: string, nodes: Record<string, ReactNode>): ReactNode[] {
  return text.split(/(\{\w+\})/g).map((part, i) => {
    const name = /^\{(\w+)\}$/.exec(part)?.[1];
    return <Fragment key={i}>{name && name in nodes ? nodes[name] : part}</Fragment>;
  });
}
