/**
 * Starts the real `jafari-nano serve` for E2E, isolated from the user's installation:
 * throwaway HOME / XDG dirs / data dir, its own port, the preview origin allowed by CORS.
 *
 * Binary: `JAFARI_NANO_BIN`, else the repository's `target/{release,debug}/jafari-nano`.
 * Optional real inference: `NANO_E2E_RUNTIME_DIR` (llama.cpp runtimes) and
 * `NANO_E2E_MODELS_DIR` (GGUF files, registered in place by the test through the UI).
 */
import { spawn, type ChildProcess } from 'node:child_process';
import { existsSync, mkdtempSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

export interface RealDaemon {
  url: string;
  pid: number;
  binary: string;
  inference: boolean;
  log: () => string;
  stop: () => Promise<void>;
}

export function findBinary(): string | null {
  const env = process.env.JAFARI_NANO_BIN;
  if (env) return existsSync(env) ? env : null;
  const repo = resolve(import.meta.dirname, '..', '..');
  for (const profile of ['release', 'debug']) {
    const p = join(
      repo,
      'target',
      profile,
      process.platform === 'win32' ? 'jafari-nano.exe' : 'jafari-nano',
    );
    if (existsSync(p)) return p;
  }
  return null;
}

async function waitHealthy(url: string, child: ChildProcess, timeoutMs: number): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (child.exitCode !== null) throw new Error(`jafari-nano serve exited with ${child.exitCode}`);
    try {
      const r = await fetch(`${url}/health`, { signal: AbortSignal.timeout(1000) });
      if (r.ok) return;
    } catch {
      /* not up yet */
    }
    await new Promise((r) => setTimeout(r, 200));
  }
  throw new Error(`jafari-nano serve did not answer /health within ${timeoutMs} ms`);
}

export async function startRealDaemon(port: number, origin: string): Promise<RealDaemon | null> {
  const binary = findBinary();
  if (!binary) return null;
  const home = mkdtempSync(join(tmpdir(), 'jafari-nano-desktop-e2e-'));
  const config = join(home, 'config', 'jafari-nano');
  mkdirSync(config, { recursive: true });
  const runtimeDir = process.env.NANO_E2E_RUNTIME_DIR;
  const modelsDir = process.env.NANO_E2E_MODELS_DIR;
  const inference = !!(runtimeDir && modelsDir && existsSync(runtimeDir) && existsSync(modelsDir));
  if (inference) {
    writeFileSync(
      join(config, 'config.toml'),
      `[inference]\nruntime_dir = ${JSON.stringify(runtimeDir)}\nmodels_dir = ${JSON.stringify(modelsDir)}\n`,
    );
  }
  const url = `http://127.0.0.1:${port}`;
  const env: NodeJS.ProcessEnv = {
    PATH: process.env.PATH,
    HOME: home,
    XDG_CONFIG_HOME: join(home, 'config'),
    XDG_DATA_HOME: join(home, 'data'),
    JAFARI_NANO_ENGINE__DATA_DIR: join(home, 'data', 'jafari-nano'),
    JAFARI_NANO_API__PORT: String(port),
    JAFARI_NANO_API__CORS_ORIGINS: JSON.stringify([origin]),
  };
  const child = spawn(binary, ['serve'], { env, stdio: ['ignore', 'pipe', 'pipe'] });
  let log = '';
  child.stdout?.on('data', (d: Buffer) => (log += d.toString()));
  child.stderr?.on('data', (d: Buffer) => (log += d.toString()));
  const stop = async () => {
    if (child.exitCode === null && child.signalCode === null) {
      const exited = new Promise<void>((r) => child.once('exit', () => r()));
      child.kill('SIGTERM');
      const timer = setTimeout(() => child.kill('SIGKILL'), 15_000);
      await exited;
      clearTimeout(timer);
    }
    rmSync(home, { recursive: true, force: true });
  };
  try {
    await waitHealthy(url, child, 30_000);
  } catch (e) {
    await stop();
    throw new Error(`${String(e)}\n${log}`, { cause: e });
  }
  return { url, pid: child.pid ?? -1, binary, inference, log: () => log, stop };
}
