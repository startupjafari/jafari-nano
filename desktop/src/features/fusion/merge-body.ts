import type { FusionMergeBody, MergeMethodInput, MethodKind } from '../../api/platform';
import type { fusionMessages } from './messages';

/**
 * Pure part of the merge form: which models are the per-input list, the client-side range
 * checks (the same limits as `MergeSpec::validate`, nano-fusion/src/merge.rs) and the body of
 * `POST /api/v1/fusion/merge`.
 *
 * The analysis and the merge disagree on `base`: in `fusion/analyze` the base is ONE OF the
 * analysed models, in `fusion/merge` it is a SEPARATE model that is not counted in the
 * per-input lists. The UI keeps one selection (the analysed set + an optional base among it);
 * this module turns it into the merge body:
 *   - methods with a base (task_arithmetic, ties, dare) → `base` = the chosen base,
 *     `models` = selection minus base, one weight/lambda per remaining model;
 *   - methods without a base (linear, slerp, passthrough) → no `base` in the body, every
 *     selected model is an input (the API rejects a base for them).
 */

export type FormMethod = 'linear' | 'slerp' | 'task_arithmetic' | 'ties' | 'dare' | 'passthrough';

export const FORM_METHODS: readonly FormMethod[] = [
  'linear',
  'slerp',
  'task_arithmetic',
  'ties',
  'dare',
  'passthrough',
];

/** Methods whose merge needs a separate base model (NEED_BASE, nano-fusion analysis.rs:62). */
export const NEEDS_BASE: ReadonlySet<FormMethod> = new Set(['task_arithmetic', 'ties', 'dare']);

export interface SliceForm {
  model: string;
  start: string;
  end: string;
}

export interface MergeForm {
  method: FormMethod;
  /** Per input model id: weight (linear/ties/dare) or lambda (task_arithmetic). */
  weights: Record<string, string>;
  lambdas: Record<string, string>;
  normalize: boolean;
  t: string;
  density: string;
  lambda: string;
  drop: string;
  ties: boolean;
  slices: SliceForm[];
  nonLayerFrom: string;
  name: string;
  displayName: string;
  destination: string;
  seed: string;
  commercial: boolean;
}

export function defaultForm(): MergeForm {
  return {
    method: 'linear',
    weights: {},
    lambdas: {},
    normalize: true,
    t: '0.5',
    density: '0.5',
    lambda: '1',
    drop: '0.5',
    ties: false,
    slices: [],
    nonLayerFrom: '',
    name: '',
    displayName: '',
    destination: '',
    seed: '0',
    commercial: false,
  };
}

/** The `MethodKind` the analysis reports for a form method (`dare` + ties → `dare_ties`). */
export function reportKind(method: FormMethod, ties: boolean): MethodKind {
  return method === 'dare' && ties ? 'dare_ties' : method;
}

/** Input models and base of the merge for the current selection and method. */
export function mergeInputs(
  selected: readonly string[],
  base: string | null,
  method: FormMethod,
): { models: string[]; base: string | null } {
  if (NEEDS_BASE.has(method) && base && selected.includes(base)) {
    return { models: selected.filter((m) => m !== base), base };
  }
  return { models: [...selected], base: null };
}

type Key = keyof typeof fusionMessages.ru;
export interface FieldIssue {
  key: Key;
  vars?: Record<string, string | number>;
}
/** Field id → problem. Per-model fields: `weight:<id>`, `lambda:<id>`; slices: `slice:<i>`. */
export type FormErrors = Record<string, FieldIssue>;

const NAME_RE = /^[A-Za-z0-9_][A-Za-z0-9._-]{0,127}$/;

function parseNum(
  raw: string,
  min: number,
  max: number,
  field: string,
  errors: FormErrors,
): number | undefined {
  const s = raw.trim().replace(',', '.');
  const v = s === '' ? NaN : Number(s);
  if (!Number.isFinite(v)) {
    errors[field] = { key: 'err.number' };
    return undefined;
  }
  if (v < min || v > max) {
    errors[field] = { key: 'err.range', vars: { min, max } };
    return undefined;
  }
  return v;
}

function parseInt0(raw: string, field: string, errors: FormErrors): number | undefined {
  const s = raw.trim();
  if (!/^\d+$/.test(s) || !Number.isSafeInteger(Number(s))) {
    errors[field] = { key: 'err.integer' };
    return undefined;
  }
  return Number(s);
}

/** Problems with the selection itself for a method (shown as the reason it is unavailable). */
export function structuralIssue(
  selected: readonly string[],
  base: string | null,
  method: FormMethod,
): FieldIssue | null {
  const { models } = mergeInputs(selected, base, method);
  if (NEEDS_BASE.has(method) && !base) return { key: 'why.needsBase' };
  if (method === 'slerp' && models.length !== 2)
    return { key: 'why.slerpTwo', vars: { count: models.length } };
  if (method === 'linear' && models.length < 2) return { key: 'why.linearTwo' };
  if (models.length < 1 || models.length > 8) return { key: 'why.count' };
  return null;
}

/**
 * Validate the form and build the merge body. Returns the body only when there are no
 * errors; `errors` maps field ids to message keys of `fusionMessages`.
 */
export function buildMergeBody(
  selected: readonly string[],
  base: string | null,
  form: MergeForm,
): { body: FusionMergeBody | null; errors: FormErrors } {
  const errors: FormErrors = {};
  const { models, base: mergeBase } = mergeInputs(selected, base, form.method);
  const structural = structuralIssue(selected, base, form.method);
  if (structural) errors.method = structural;

  const perModel = (
    src: Record<string, string>,
    prefix: string,
    min: number,
    max: number,
  ): number[] =>
    models.map((m) => parseNum(src[m] ?? '1', min, max, `${prefix}:${m}`, errors) ?? 0);

  let method: MergeMethodInput;
  switch (form.method) {
    case 'linear':
      method = {
        method: 'linear',
        weights: perModel(form.weights, 'weight', -100, 100),
        normalize: form.normalize,
      };
      break;
    case 'slerp':
      method = { method: 'slerp', t: parseNum(form.t, 0, 1, 't', errors) ?? 0 };
      break;
    case 'task_arithmetic':
      method = { method: 'task_arithmetic', lambdas: perModel(form.lambdas, 'lambda', -10, 10) };
      break;
    case 'ties':
      method = {
        method: 'ties',
        weights: perModel(form.weights, 'weight', 0, 100),
        density: parseNum(form.density, 0, 1, 'density', errors) ?? 0,
        lambda: parseNum(form.lambda, -10, 10, 'lambda', errors) ?? 1,
      };
      break;
    case 'dare':
      method = {
        method: 'dare',
        weights: perModel(form.weights, 'weight', 0, 100),
        drop: parseNum(form.drop, 0, 0.999, 'drop', errors) ?? 0,
        lambda: parseNum(form.lambda, -10, 10, 'lambda', errors) ?? 1,
        ties: form.ties,
      };
      break;
    case 'passthrough': {
      if (form.slices.length === 0) errors.slices = { key: 'err.noSlices' };
      const slices = form.slices.map((s, i) => {
        const model = models.indexOf(s.model);
        if (model < 0) errors[`slice:${i}`] = { key: 'err.sliceModel' };
        const start = parseInt0(s.start, `slice:${i}`, errors);
        const end = parseInt0(s.end, `slice:${i}`, errors);
        if (start !== undefined && end !== undefined && start >= end && !errors[`slice:${i}`])
          errors[`slice:${i}`] = { key: 'err.sliceOrder' };
        return { model: Math.max(model, 0), start: start ?? 0, end: end ?? 0 };
      });
      const from = form.nonLayerFrom ? models.indexOf(form.nonLayerFrom) : 0;
      if (from < 0) errors.nonLayerFrom = { key: 'err.sliceModel' };
      method = { method: 'passthrough', slices, non_layer_from: Math.max(from, 0) };
      break;
    }
  }

  const name = form.name.trim();
  if (!name) errors.name = { key: 'err.nameRequired' };
  else if (!NAME_RE.test(name) || name.includes('..')) errors.name = { key: 'err.name' };
  const seed = parseInt0(form.seed.trim() || '0', 'seed', errors);
  const destination = form.destination.trim();
  if (destination && !destination.startsWith('/') && !/^[A-Za-z]:[\\/]/.test(destination))
    errors.destination = { key: 'err.absolute' };

  if (Object.keys(errors).length > 0) return { body: null, errors };
  const body: FusionMergeBody = {
    models,
    method,
    seed: seed ?? 0,
    name,
    commercial: form.commercial,
  };
  if (mergeBase) body.base = mergeBase;
  if (form.displayName.trim()) body.display_name = form.displayName.trim();
  if (destination) body.destination = destination;
  return { body, errors };
}
