import type { CodecPolicy, LicenseOperation } from '../../api/platform';

/**
 * The genome_convert codec policy form (`CodecPolicy`, nano-api platform/ops.rs:286) and its
 * client-side checks — the same limits the daemon enforces (ops.rs:323-338), so a mistake is
 * shown next to the field instead of coming back as a 400.
 */
export type PolicyName = CodecPolicy['policy'];
export const POLICIES: PolicyName[] = ['lossless', 'raw-bf16', 'rtn', 'hadamard-rtn'];

export const BITS_MIN = 2;
export const BITS_MAX = 8;
export const GROUP_MAX = 65_536;
export const GROUP_DEFAULT = 128;
export const SEARCH_MAX = 64;

export interface CodecForm {
  policy: PolicyName;
  bits: string;
  group: string;
  search: string;
  symmetric: boolean;
}

export const DEFAULT_CODEC: CodecForm = {
  policy: 'rtn',
  bits: '4',
  group: String(GROUP_DEFAULT),
  search: '0',
  symmetric: false,
};

/** rtn / hadamard-rtn take parameters; lossless and raw-bf16 do not. */
export function hasParams(p: PolicyName): p is 'rtn' | 'hadamard-rtn' {
  return p === 'rtn' || p === 'hadamard-rtn';
}

/** Lossy policies change the weights (license operation `quantize`); lossless is `local_use`. */
export function isLossy(p: PolicyName): boolean {
  return p !== 'lossless';
}

export function licenseOperation(p: PolicyName): LicenseOperation {
  return isLossy(p) ? 'quantize' : 'local_use';
}

export type CodecErrors = Partial<Record<'bits' | 'group' | 'search', 'int' | 'range'>>;

function intIn(s: string, min: number, max: number): 'int' | 'range' | null {
  const v = s.trim();
  if (!/^\d+$/.test(v)) return 'int';
  const n = Number(v);
  return n < min || n > max ? 'range' : null;
}

export function validateCodec(f: CodecForm): CodecErrors {
  if (!hasParams(f.policy)) return {};
  const out: CodecErrors = {};
  const bits = intIn(f.bits, BITS_MIN, BITS_MAX);
  const group = intIn(f.group, 0, GROUP_MAX);
  const search = intIn(f.search, 0, SEARCH_MAX);
  if (bits) out.bits = bits;
  if (group) out.group = group;
  if (search) out.search = search;
  return out;
}

/** The wire body of a valid form (call `validateCodec` first). */
export function codecPolicy(f: CodecForm): CodecPolicy {
  if (!hasParams(f.policy)) return { policy: f.policy };
  return {
    policy: f.policy,
    bits: Number(f.bits.trim()),
    group: Number(f.group.trim()),
    symmetric: f.symmetric,
    search: Number(f.search.trim()),
  };
}

/** The daemon's rule for a new model id (`plain name`, ≤ 128, no leading dot, no separators). */
export function isPlainName(name: string): boolean {
  return /^[A-Za-z0-9_][A-Za-z0-9._-]{0,127}$/.test(name);
}

/** A default name for the converted model: `<source>-<policy>[-q<bits>]`. */
export function suggestName(source: string, f: CodecForm): string {
  const suffix = hasParams(f.policy) ? `${f.policy}-q${f.bits.trim() || '?'}` : f.policy;
  return `${source}-${suffix}`.slice(0, 128);
}
