import { runtimePending } from '../../api/platform';
import type { ModelRecord, ModelSpec, ModelStatus } from '../../api/types';

/**
 * Library facts derived from a registry record. Pure helpers (tested) shared by the list and
 * the detail of the Models screen.
 */

/** Serde spells `Model2Vec` as `model2_vec`, `as_str()`/openapi as `model2vec`: one value. */
export function modelFormat(spec: Pick<ModelSpec, 'format'>): string {
  const f = typeof spec.format === 'string' ? spec.format.toLowerCase() : '';
  if (f === 'model2_vec') return 'model2vec';
  return f || 'unknown';
}

/** Product names of the formats (the same in every language). `remote` is translated. */
export const FORMAT_NAMES: Record<string, string> = {
  gguf: 'GGUF',
  safetensors: 'safetensors',
  jng: 'JNG',
  model2vec: 'Model2Vec',
  onnx: 'ONNX',
};

/**
 * safetensors directories and `.jng` sets are registered but cannot run yet: llama-server
 * runs GGUF only, `nano-runtime` is pending (`ModelFormat::runtime_pending`, which the API
 * does not serialise).
 */
export function isRuntimePending(m: ModelStatus): boolean {
  // Mirrors nano-core `ModelSpec::runtime_pending()`: a safetensors/.jng model the
  // Jafari runtime accepted gets capabilities at registration and is runnable.
  return (
    runtimePending(modelFormat(m.record.spec)) && (m.record.spec.capabilities ?? []).length === 0
  );
}

/** A remote endpoint (no files on the server): file operations do not apply. */
export function isEndpoint(m: ModelStatus): boolean {
  return m.record.install === 'endpoint' || m.record.spec.source.kind === 'endpoint';
}

/** Weight files Nano placed itself: removing the model may delete them too. */
export function ownsWeights(m: ModelStatus): boolean {
  return ['copied', 'hardlinked', 'moved', 'downloaded', 'derived'].includes(m.record.install);
}

/** The error text of an adjacently tagged `ModelState` (`{state:"error", detail:"…"}`). */
export function stateDetail(state: { state: string; detail?: unknown }): string | null {
  return state.state === 'error' && typeof state.detail === 'string' ? state.detail : null;
}

/**
 * An absolute path on the server: POSIX (`/srv/models`) or Windows (`D:\models`, `\\host\share`).
 * The daemon decides whether it lies inside its allowed directories; the UI only rejects what
 * can never be valid (empty, relative).
 */
export function isAbsoluteServerPath(p: string): boolean {
  const s = p.trim();
  return s.startsWith('/') || /^[A-Za-z]:[\\/]/.test(s) || s.startsWith('\\\\');
}

/** A registry id the daemon can accept: no spaces or path separators, not starting with a dot. */
export function isPlainId(id: string): boolean {
  return /^[A-Za-z0-9_][A-Za-z0-9._-]{0,127}$/.test(id.trim());
}

/**
 * The model's license needs an explicit decision before local use and none is recorded:
 * mirrors the registry gate (`ModelRecord::check_license`, TD-004): until accepted the
 * router does not route to the model and loading it is refused.
 */
export function needsLicenseAcceptance(record: Pick<ModelRecord, 'spec' | 'license_accepted'>) {
  return Boolean(record.spec.license?.requires_acceptance) && !record.license_accepted;
}
