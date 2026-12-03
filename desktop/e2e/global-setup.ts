import { startMockDaemon } from './mock-daemon';
import { startRealDaemon } from './real-daemon';

export const PREVIEW_ORIGIN = 'http://127.0.0.1:1431';
const MOCK_PORT = 18690;
const REAL_PORT = 18691;

/**
 * Starts the mock daemon (always) and the real `jafari-nano serve` (when a binary is
 * found). Their URLs reach the tests through the environment; teardown stops both.
 */
export default async function globalSetup() {
  const mock = await startMockDaemon(MOCK_PORT);
  process.env.NANO_E2E_MOCK_URL = mock.url;
  const real = process.env.NANO_E2E_NO_REAL
    ? null
    : await startRealDaemon(REAL_PORT, PREVIEW_ORIGIN);
  if (real) {
    process.env.NANO_E2E_REAL_URL = real.url;
    process.env.NANO_E2E_REAL_INFERENCE = real.inference ? '1' : '';
    console.log(
      `[e2e] real jafari-nano serve: ${real.binary} (pid ${real.pid}) at ${real.url}${real.inference ? ', with inference' : ''}`,
    );
  } else {
    console.log('[e2e] no jafari-nano binary: only the mock daemon is used');
  }
  return async () => {
    await mock.close();
    await real?.stop();
  };
}
