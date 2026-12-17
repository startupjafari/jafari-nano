import type {
  GenomeOptimizeBody,
  OptimizeCustomTargets,
  OptimizeEmbeddings,
  OptimizeProfile,
  OptimizeThresholds,
} from '../../api/platform';
import { isPlainName } from './codec';

/**
 * The genome_optimize form (`POST /api/v1/genome/optimize`) and its client-side checks.
 * Profile defaults are the table of `docs/platform/nano-pipeline.md` §2 — shown as the
 * profile's target, never as a promise: the Quality Guard checks every result.
 */
export const PROFILES: OptimizeProfile[] = [
  'maximum-performance',
  'balanced',
  'maximum-quality',
  'maximum-compression',
  'lossless',
  'auto',
  'custom',
];

export interface ProfileTargets {
  /** Body bits per weight (true stored size); null — lossless (no budget). */
  bits: number | null;
  thresholds: OptimizeThresholds;
}

/** Defaults of the fixed profiles (nano-pipeline.md §2); `auto` and `custom` have none. */
export const PROFILE_TARGETS: Partial<Record<OptimizeProfile, ProfileTargets>> = {
  lossless: { bits: null, thresholds: { max_kl: 0, max_ppl_ratio: 1, min_top1: 1 } },
  'maximum-quality': { bits: 6, thresholds: { max_kl: 0.02, max_ppl_ratio: 1.02, min_top1: 0.9 } },
  balanced: { bits: 4.25, thresholds: { max_kl: 0.1, max_ppl_ratio: 1.1, min_top1: 0.8 } },
  'maximum-performance': {
    bits: 4.5,
    thresholds: { max_kl: 0.15, max_ppl_ratio: 1.15, min_top1: 0.8 },
  },
  'maximum-compression': {
    bits: 3,
    thresholds: { max_kl: 0.6, max_ppl_ratio: 1.8, min_top1: 0.55 },
  },
};

export const EMBEDDINGS: OptimizeEmbeddings[] = ['int8', 'int4', 'lossless'];

export const TARGET_BITS_MIN = 2;
export const TARGET_BITS_MAX = 16;
export const TOKENS_MIN = 512;
export const TOKENS_MAX = 65_536;
export const TOKENS_DEFAULT = 8192;

/** Server defaults of the texts (relative to the daemon's data dir). */
export const DEFAULT_CALIBRATION = '<data_dir>/optimize/texts/calibration.txt';
export const DEFAULT_EVALUATION = '<data_dir>/optimize/texts/evaluation.txt';

export interface CustomForm {
  targetBits: string;
  maxKl: string;
  maxPplRatio: string;
  minTop1: string;
  nativeOnly: boolean;
  embeddings: OptimizeEmbeddings;
}

export const DEFAULT_CUSTOM: CustomForm = {
  targetBits: '4.5',
  maxKl: '0.15',
  maxPplRatio: '1.15',
  minTop1: '0.8',
  nativeOnly: false,
  embeddings: 'int8',
};

export interface OptimizeForm {
  model: string;
  profile: OptimizeProfile;
  custom: CustomForm;
  calibration: string;
  evaluation: string;
  calibrationTokens: string;
  evaluationTokens: string;
  name: string;
  displayName: string;
  destination: string;
  commercial: boolean;
}

export type OptimizeError =
  | 'model'
  | 'targetBits'
  | 'maxKl'
  | 'maxPplRatio'
  | 'minTop1'
  | 'calibration'
  | 'evaluation'
  | 'sameTexts'
  | 'calibrationTokens'
  | 'evaluationTokens'
  | 'name'
  | 'nameInvalid'
  | 'displayName'
  | 'destination';

/** A decimal typed with a dot or a comma (ru/kk keyboards); NaN if it is not a number. */
export function decimal(s: string): number {
  const v = s.trim().replace(',', '.');
  return /^\d+(\.\d+)?$/.test(v) ? Number(v) : Number.NaN;
}

/** An absolute server path (POSIX, `C:\…`, `\\host\share`); the daemon checks allowed dirs. */
export function isAbsolutePath(p: string): boolean {
  return p.startsWith('/') || /^[A-Za-z]:[\\/]/.test(p) || p.startsWith('\\\\');
}

function tokensInvalid(s: string): boolean {
  const v = s.trim();
  if (!v) return false;
  if (!/^\d+$/.test(v)) return true;
  const n = Number(v);
  return n < TOKENS_MIN || n > TOKENS_MAX;
}

/** Default id of the new model: `<model>-<profile>` (the daemon's default too). */
export function suggestOptimizeName(model: string, profile: OptimizeProfile): string {
  return `${model}-${profile}`.slice(0, 128);
}

export function validateOptimize(f: OptimizeForm): Set<OptimizeError> {
  const out = new Set<OptimizeError>();
  if (!f.model) out.add('model');
  if (f.profile === 'custom') {
    const bits = decimal(f.custom.targetBits);
    if (!(bits >= TARGET_BITS_MIN && bits <= TARGET_BITS_MAX)) out.add('targetBits');
    if (!(decimal(f.custom.maxKl) >= 0)) out.add('maxKl');
    if (!(decimal(f.custom.maxPplRatio) >= 1)) out.add('maxPplRatio');
    const top1 = decimal(f.custom.minTop1);
    if (!(top1 >= 0 && top1 <= 1)) out.add('minTop1');
  }
  const cal = f.calibration.trim();
  const ev = f.evaluation.trim();
  if (cal && !isAbsolutePath(cal)) out.add('calibration');
  if (ev && !isAbsolutePath(ev)) out.add('evaluation');
  if (cal && ev && cal === ev) out.add('sameTexts');
  if (tokensInvalid(f.calibrationTokens)) out.add('calibrationTokens');
  if (tokensInvalid(f.evaluationTokens)) out.add('evaluationTokens');
  const name = f.name.trim();
  if (!name) out.add('name');
  else if (!isPlainName(name)) out.add('nameInvalid');
  if (f.displayName.trim().length > 200) out.add('displayName');
  const dest = f.destination.trim();
  if (dest && !isAbsolutePath(dest)) out.add('destination');
  return out;
}

export function customTargets(c: CustomForm): OptimizeCustomTargets {
  return {
    target_bits: decimal(c.targetBits),
    max_kl: decimal(c.maxKl),
    max_ppl_ratio: decimal(c.maxPplRatio),
    min_top1: decimal(c.minTop1),
    native_only: c.nativeOnly,
    embeddings: c.embeddings,
  };
}

/**
 * The wire body of a valid form (call `validateOptimize` first). Optional values the user
 * left empty are omitted, so the daemon applies its own defaults; `custom` is sent only with
 * the `custom` profile (the daemon refuses it otherwise).
 */
export function optimizeBody(f: OptimizeForm): GenomeOptimizeBody {
  const body: GenomeOptimizeBody = { model: f.model, profile: f.profile };
  if (f.profile === 'custom') body.custom = customTargets(f.custom);
  const cal = f.calibration.trim();
  const ev = f.evaluation.trim();
  if (cal) body.calibration = cal;
  if (ev) body.evaluation = ev;
  if (f.calibrationTokens.trim()) body.calibration_tokens = Number(f.calibrationTokens.trim());
  if (f.evaluationTokens.trim()) body.evaluation_tokens = Number(f.evaluationTokens.trim());
  body.name = f.name.trim();
  if (f.displayName.trim()) body.display_name = f.displayName.trim();
  if (f.destination.trim()) body.destination = f.destination.trim();
  body.commercial = f.commercial;
  return body;
}
