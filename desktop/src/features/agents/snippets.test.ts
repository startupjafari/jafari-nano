import { describe, expect, it } from 'vitest';

import {
  claudeCodeCommands,
  claudeDesktopConfig,
  commandLine,
  cursorConfig,
  terminalEntry,
} from './snippets';

const URL_ = 'http://127.0.0.1:8690/mcp';

describe('MCP client snippets', () => {
  it('Claude Desktop: stdio entry, env with the placeholder only when auth is required', () => {
    expect(JSON.parse(claudeDesktopConfig(false))).toEqual({
      mcpServers: { 'jafari-nano': { command: 'jafari-nano', args: ['mcp'] } },
    });
    expect(JSON.parse(claudeDesktopConfig(true))).toEqual({
      mcpServers: {
        'jafari-nano': {
          command: 'jafari-nano',
          args: ['mcp'],
          env: { JAFARI_NANO_API_KEY: '<API_KEY>' },
        },
      },
    });
  });

  it('Claude Code: http and stdio commands; the Bearer header only with auth', () => {
    expect(claudeCodeCommands(URL_, false)).toEqual({
      http: `claude mcp add --transport http jafari-nano ${URL_}`,
      stdio: 'claude mcp add jafari-nano -- jafari-nano mcp',
    });
    expect(claudeCodeCommands(URL_, true)).toEqual({
      http: `claude mcp add --transport http jafari-nano ${URL_} --header "Authorization: Bearer <API_KEY>"`,
      stdio: 'claude mcp add jafari-nano -e JAFARI_NANO_API_KEY=<API_KEY> -- jafari-nano mcp',
    });
  });

  it('Cursor: url entry, headers only with auth', () => {
    expect(JSON.parse(cursorConfig(URL_, false))).toEqual({
      mcpServers: { 'jafari-nano': { url: URL_ } },
    });
    expect(JSON.parse(cursorConfig(URL_, true))).toEqual({
      mcpServers: {
        'jafari-nano': { url: URL_, headers: { Authorization: 'Bearer <API_KEY>' } },
      },
    });
  });

  it('Jafari Terminal: a generic stdio server entry', () => {
    expect(JSON.parse(terminalEntry(false))).toEqual({
      name: 'jafari-nano',
      command: 'jafari-nano',
      args: ['mcp'],
    });
    expect(JSON.parse(terminalEntry(true))).toMatchObject({
      env: { JAFARI_NANO_API_KEY: '<API_KEY>' },
    });
  });

  it('snippets are pretty-printed and never contain anything but the placeholder key', () => {
    expect(claudeDesktopConfig(true)).toContain('\n  "mcpServers"');
    for (const s of [
      claudeDesktopConfig(true),
      cursorConfig(URL_, true),
      terminalEntry(true),
      ...Object.values(claudeCodeCommands(URL_, true)),
    ]) {
      expect(s).not.toMatch(/jnk_/);
      expect(s).toContain('<API_KEY>');
    }
  });

  it('commandLine quotes arguments with spaces', () => {
    expect(commandLine('jafari-nano', ['mcp'])).toBe('jafari-nano mcp');
    expect(commandLine('/opt/my apps/jafari-nano', ['mcp', '--config', 'a b.toml'])).toBe(
      '"/opt/my apps/jafari-nano" mcp --config "a b.toml"',
    );
  });
});
