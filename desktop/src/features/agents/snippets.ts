/**
 * Client configurations for the Jafari Nano MCP server (pure, unit-tested). A real key never
 * goes into a snippet: when the server requires auth, the snippet carries `API_KEY_PLACEHOLDER`
 * for the user to replace.
 *
 * The stdio command is the client-side `jafari-nano mcp` (the binary on the user's PATH), not
 * the daemon's `stdio.command` from `GET /api/v1/mcp`: that one is a path on the server host,
 * which a remote client does not have.
 */
export const API_KEY_PLACEHOLDER = '<API_KEY>';
export const API_KEY_ENV = 'JAFARI_NANO_API_KEY';
export const SERVER_KEY = 'jafari-nano';
export const STDIO_COMMAND = 'jafari-nano';
export const STDIO_ARGS = ['mcp'] as const;
export const CLAUDE_DESKTOP_FILE = 'claude_desktop_config.json';
export const CURSOR_FILE = '.cursor/mcp.json';

const pretty = (v: unknown) => JSON.stringify(v, null, 2);
const bearer = `Bearer ${API_KEY_PLACEHOLDER}`;

/** `claude_desktop_config.json` (stdio). */
export function claudeDesktopConfig(auth: boolean): string {
  return pretty({
    mcpServers: {
      [SERVER_KEY]: {
        command: STDIO_COMMAND,
        args: [...STDIO_ARGS],
        ...(auth ? { env: { [API_KEY_ENV]: API_KEY_PLACEHOLDER } } : {}),
      },
    },
  });
}

/** Claude Code: `claude mcp add` over HTTP (to the running daemon) and over stdio. */
export function claudeCodeCommands(
  httpUrl: string,
  auth: boolean,
): { http: string; stdio: string } {
  const header = auth ? ` --header "Authorization: ${bearer}"` : '';
  const env = auth ? ` -e ${API_KEY_ENV}=${API_KEY_PLACEHOLDER}` : '';
  return {
    http: `claude mcp add --transport http ${SERVER_KEY} ${httpUrl}${header}`,
    stdio: `claude mcp add ${SERVER_KEY}${env} -- ${STDIO_COMMAND} ${STDIO_ARGS.join(' ')}`,
  };
}

/** Cursor `.cursor/mcp.json` (HTTP). */
export function cursorConfig(httpUrl: string, auth: boolean): string {
  return pretty({
    mcpServers: {
      [SERVER_KEY]: {
        url: httpUrl,
        ...(auth ? { headers: { Authorization: bearer } } : {}),
      },
    },
  });
}

/** Jafari Terminal: a generic stdio MCP server entry. */
export function terminalEntry(auth: boolean): string {
  return pretty({
    name: SERVER_KEY,
    command: STDIO_COMMAND,
    args: [...STDIO_ARGS],
    ...(auth ? { env: { [API_KEY_ENV]: API_KEY_PLACEHOLDER } } : {}),
  });
}

/** `command arg1 arg2` for display; arguments with spaces are quoted. */
export function commandLine(command: string, args: readonly string[]): string {
  const q = (s: string) => (/[\s"']/.test(s) || s === '' ? JSON.stringify(s) : s);
  return [command, ...args].map(q).join(' ');
}
