import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import type { ReactElement } from 'react';
import { afterEach, describe, expect, it } from 'vitest';

import type { GenomeOptimizeResult, OptimizeAttempt, OptimizeQuality } from '../../api/platform';
import type { Job } from '../../api/types';
import { useUi } from '../../app/ui-store';
import { stopConnectionPolling, useConnection } from '../../daemon/store';
import { setLocale } from '../../shared/lib/i18n';
import { ConfirmProvider } from '../../shared/ui/confirm-dialog';
import { TooltipProvider } from '../../shared/ui/tooltip';
import * as fx from '../../test/fixtures';
import * as lib from '../../test/fixtures-library';
import { connectMock, jsonResponse, wireError } from '../../test/mock-api';
import { license409, licenseForbidden } from '../../test/platform-fixtures';
import { OptimizationView } from './OptimizationView';
import { codecPolicy, suggestName, validateCodec, DEFAULT_CODEC } from './codec';
import { DEFAULT_CUSTOM, optimizeBody, validateOptimize, type OptimizeForm } from './optimize';
import { stageStates } from './OptimizePanel';

afterEach(() => {
  setLocale('ru');
  stopConnectionPolling();
  useConnection.setState({ phase: 'init', client: null, ready: null, health: null, error: null });
});

function renderB(ui: ReactElement) {
  return render(
    <ConfirmProvider>
      <TooltipProvider>{ui}</TooltipProvider>
    </ConfirmProvider>,
  );
}

const convertJob: Job = {
  id: 'job-convert',
  kind: 'genome_convert',
  state: 'succeeded',
  progress: 1,
  message: 'encoded lm_head.weight',
  created_at: 1,
  started_at: 1,
  finished_at: 2,
  cancel_requested: false,
  result: lib.convertedRecord,
  error: null,
};

const verifyJob: Job = {
  ...convertJob,
  id: 'job-verify',
  kind: 'genome_verify',
  progress: null,
  message: 'verifying tiny-llm-rtn-q4',
  result: lib.verifyOk,
};

type Body = Record<string, unknown>;

function mock(convert: (body: Body, n: number) => Response) {
  const bodies: Body[] = [];
  connectMock(
    {
      '/api/v1/models': { models: lib.libraryModels },
      '/api/v1/genome/inspect/tiny-llm-rtn-q4': lib.genomeInspect,
      '/api/v1/genome/verify/tiny-llm-rtn-q4': () => jsonResponse(verifyJob, 202),
      '/api/v1/genome/convert': (_u: URL, init: RequestInit) => {
        const body = JSON.parse(String(init.body)) as Body;
        bodies.push(body);
        return convert(body, bodies.length);
      },
    },
    fx.readyFull,
  );
  return bodies;
}

describe('codec policy form', () => {
  it('validates the daemon limits and builds the tagged policy', () => {
    expect(validateCodec(DEFAULT_CODEC)).toEqual({});
    expect(validateCodec({ ...DEFAULT_CODEC, bits: '1', group: '65537', search: 'x' })).toEqual({
      bits: 'range',
      group: 'range',
      search: 'int',
    });
    // lossless / raw-bf16 take no parameters: nothing to validate.
    expect(validateCodec({ ...DEFAULT_CODEC, policy: 'lossless', bits: '99' })).toEqual({});
    expect(codecPolicy({ ...DEFAULT_CODEC, policy: 'raw-bf16' })).toEqual({ policy: 'raw-bf16' });
    expect(codecPolicy({ ...DEFAULT_CODEC, policy: 'hadamard-rtn', group: '0' })).toEqual({
      policy: 'hadamard-rtn',
      bits: 4,
      group: 0,
      symmetric: false,
      search: 0,
    });
    expect(suggestName('tiny-llm', DEFAULT_CODEC)).toBe('tiny-llm-rtn-q4');
  });
});

describe('Optimization screen', () => {
  it('offers only safetensors sources; the multi-stage pipeline is a real panel now', async () => {
    mock(() => jsonResponse(convertJob, 202));
    const { container } = renderB(<OptimizationView />);
    const source = await screen.findByRole('combobox', { name: 'Исходная модель (safetensors)' });
    expect(source).toHaveTextContent('Tiny LLM 0.5B');
    fireEvent.keyDown(source, { key: 'Enter' });
    const options = await screen.findAllByRole('option');
    expect(options.map((o) => o.textContent)).toEqual(['Tiny LLM 0.5B']);
    fireEvent.keyDown(options[0]!, { key: 'Escape' });
    expect(container.querySelector('[data-coming-later]')).toBeNull();
    expect(container.querySelector('[data-optimize-form]')).not.toBeNull();
    expect(screen.getByRole('button', { name: 'Оптимизировать' })).toBeInTheDocument();
    // rtn is lossy: license operation «квантование».
    expect(container.querySelector('[data-policy="rtn"]')).toHaveTextContent('с потерями');
    expect(container.querySelector('[data-policy="rtn"]')).toHaveTextContent('квантование');
  });

  it('validates bits, group, search and the name on the fields; nothing is sent', async () => {
    const bodies = mock(() => jsonResponse(convertJob, 202));
    renderB(<OptimizationView />);
    await screen.findByRole('combobox', { name: 'Исходная модель (safetensors)' });
    fireEvent.change(screen.getByLabelText('Бит на вес'), { target: { value: '9' } });
    fireEvent.change(screen.getByLabelText('Группа'), { target: { value: '70000' } });
    fireEvent.change(screen.getByLabelText('Поиск масштаба'), { target: { value: '65' } });
    fireEvent.change(screen.getByLabelText('Идентификатор новой модели'), {
      target: { value: '.hidden' },
    });
    fireEvent.change(screen.getByLabelText(/Каталог на сервере/), {
      target: { value: 'relative/dir' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Конвертировать' }));
    expect(screen.getByLabelText('Бит на вес')).toHaveAttribute('aria-invalid', 'true');
    expect(screen.getByText('Целое число от 2 до 8')).toBeInTheDocument();
    expect(screen.getByText('Целое число от 0 до 65536')).toBeInTheDocument();
    expect(screen.getByText('Целое число от 0 до 64')).toBeInTheDocument();
    expect(screen.getByLabelText('Идентификатор новой модели')).toHaveAttribute(
      'aria-invalid',
      'true',
    );
    expect(screen.getByText('Нужен абсолютный путь на сервере')).toBeInTheDocument();
    expect(bodies).toEqual([]);
  });

  it('409 → license dialog → retried with accept_license; the result is inspected', async () => {
    const bodies = mock((_b, n) =>
      n === 1 ? jsonResponse(license409, 409) : jsonResponse(convertJob, 202),
    );
    const { container } = renderB(<OptimizationView />);
    await screen.findByRole('combobox', { name: 'Исходная модель (safetensors)' });
    fireEvent.click(screen.getByLabelText('Коммерческое использование результата'));
    fireEvent.click(screen.getByRole('button', { name: 'Конвертировать' }));

    const dialog = await screen.findByRole('dialog');
    expect(bodies).toHaveLength(1);
    expect(bodies[0]).toEqual({
      model: 'tiny-llm',
      codec: { policy: 'rtn', bits: 4, group: 128, symmetric: false, search: 0 },
      name: 'tiny-llm-rtn-q4',
      display_name: null,
      destination: null,
      commercial: true,
      accept_license: false,
    });
    fireEvent.click(dialog.querySelector('#license-confirm-check')!);
    fireEvent.click(within(dialog).getByRole('button', { name: 'Принять и продолжить' }));

    await waitFor(() => expect(bodies).toHaveLength(2));
    expect(bodies[1]).toMatchObject({ model: 'tiny-llm', accept_license: true, commercial: true });

    // The job card shows the daemon's own progress message; there are no stages.
    expect(await screen.findByText('encoded lm_head.weight')).toBeInTheDocument();
    const result = await waitFor(() => {
      const el = container.querySelector('[data-result="tiny-llm-rtn-q4"]');
      expect(el).not.toBeNull();
      return el as HTMLElement;
    });
    await within(result).findByText('jafari-nano 0.4.0');
    const codecs = result.querySelector('[data-table="codecs"]') as HTMLElement;
    expect(within(codecs).getByText('rtn')).toBeInTheDocument();
    expect(within(codecs).getByText('4,49')).toBeInTheDocument();
    const sections = result.querySelector('[data-table="sections"]') as HTMLElement;
    expect(within(sections).getByText('model_manifest (1)')).toBeInTheDocument();
    expect(within(sections).getByText('tokenizer.json')).toBeInTheDocument();
    expect(within(result).getByText('4,64')).toBeInTheDocument();
  });

  it('declining the license sends nothing more', async () => {
    const bodies = mock(() => jsonResponse(license409, 409));
    renderB(<OptimizationView />);
    await screen.findByRole('combobox', { name: 'Исходная модель (safetensors)' });
    fireEvent.click(screen.getByRole('button', { name: 'Конвертировать' }));
    const dialog = await screen.findByRole('dialog');
    fireEvent.click(within(dialog).getByRole('button', { name: 'Отменить' }));
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull());
    expect(bodies).toHaveLength(1);
  });

  it('a 403 with a forbidden license shows the verdict, not a toast', async () => {
    mock(() =>
      jsonResponse(
        {
          error: {
            code: 'permission_denied',
            message: 'license forbids `quantize`',
            retryable: false,
            type: 'permission_error',
            request_id: 'req-f',
          },
          license: licenseForbidden,
        },
        403,
      ),
    );
    const { container } = renderB(<OptimizationView />);
    await screen.findByRole('combobox', { name: 'Исходная модель (safetensors)' });
    fireEvent.click(screen.getByRole('button', { name: 'Конвертировать' }));
    await waitFor(() => expect(container.querySelector('[data-license-forbidden]')).not.toBeNull());
  });

  it('a plain 403 (not an admin key) is not mistaken for a license verdict', async () => {
    mock(() => wireError('permission_denied', 'admin key required', 403));
    const { container } = renderB(<OptimizationView />);
    await screen.findByRole('combobox', { name: 'Исходная модель (safetensors)' });
    fireEvent.click(screen.getByRole('button', { name: 'Конвертировать' }));
    await new Promise((r) => setTimeout(r, 50));
    expect(container.querySelector('[data-license-forbidden]')).toBeNull();
  });

  it('inspect and verify a .jng model', async () => {
    mock(() => jsonResponse(convertJob, 202));
    const { container } = renderB(<OptimizationView />);
    const pick = await screen.findByRole('combobox', { name: 'Модель' });
    expect(pick).toHaveTextContent('tiny-llm-rtn-q4');
    fireEvent.click(screen.getByRole('button', { name: 'Показать состав' }));
    const report = await waitFor(() => {
      const el = container.querySelector('[data-genome="tiny-llm-rtn-q4"]');
      expect(el).not.toBeNull();
      return el as HTMLElement;
    });
    expect(within(report).getByText('model.layers.0.self_attn.q_proj.weight')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Проверить целостность' }));
    const verdict = await waitFor(() => {
      const el = container.querySelector('[data-verify]');
      expect(el).not.toBeNull();
      return el as HTMLElement;
    });
    expect(verdict).toHaveAttribute('data-verify', 'ok');
    expect(verdict).toHaveTextContent('tiny-llm-rtn-q4: набор .jng цел');
  });

  it('in English the screen has no Cyrillic text', async () => {
    setLocale('en');
    mock(() => jsonResponse(convertJob, 202));
    renderB(<OptimizationView />);
    await screen.findByRole('combobox', { name: 'Source model (safetensors)' });
    fireEvent.click(screen.getByRole('button', { name: 'Show contents' }));
    await screen.findByText('model_manifest (1)');
    await waitFor(() => expect(screen.queryAllByRole('status')).toHaveLength(0));
    const text = [
      document.body.textContent ?? '',
      ...[...document.body.querySelectorAll('*')].flatMap((el) =>
        ['aria-label', 'placeholder', 'title'].map((a) => el.getAttribute(a) ?? ''),
      ),
    ].join('\n');
    expect(text).not.toMatch(/[А-Яа-яЁё]/);
  });
});

// ---------------------------------------------------------------------------------------
// Multi-stage optimization (genome_optimize)
// ---------------------------------------------------------------------------------------

const q = (mean_kl: number, ppl_ratio: number, top1_agreement: number): OptimizeQuality => ({
  tokens_scored: 8176,
  ppl: 21.3 * ppl_ratio,
  ppl_ref: 21.3,
  ppl_ratio,
  mean_kl,
  top1_agreement,
  top1_accuracy: 0.35,
  seconds: 12.5,
});

const attempt = (
  iteration: number,
  quality: OptimizeQuality,
  passed: boolean,
  failures: string[] = [],
): OptimizeAttempt => ({
  iteration,
  method: 'allocate rtn/gptq native',
  body_bits: 4.49,
  file_bytes: 91_000_000,
  quality,
  passed,
  failures,
});

const thresholds = { max_kl: 0.15, max_ppl_ratio: 1.15, min_top1: 0.8 };

function optimizeResult(passed: boolean): GenomeOptimizeResult {
  const attempts = passed
    ? [
        attempt(0, q(0.21, 1.19, 0.77), false, ['mean KL 0.21 > 0.15']),
        attempt(1, q(0.089, 1.1, 0.85), true),
      ]
    : [
        attempt(0, q(0.41, 1.52, 0.66), false, ['mean KL 0.41 > 0.15', 'ppl ratio 1.52 > 1.15']),
        attempt(1, q(0.38, 1.47, 0.68), false, ['mean KL 0.38 > 0.15', 'ppl ratio 1.47 > 1.15']),
      ];
  return {
    passed,
    status: passed ? 'passed' : 'failed-quality-guard',
    model: passed
      ? {
          ...lib.convertedRecord,
          spec: { ...lib.convertedRecord.spec, id: 'tiny-llm-maximum-performance' },
          path: '/srv/nano/models/tiny-llm-maximum-performance/tiny-llm-maximum-performance.jng',
        }
      : null,
    report_json: '/data/optimize/reports/tiny-llm-maximum-performance-1765100000.report.json',
    report_md: '/data/optimize/reports/tiny-llm-maximum-performance-1765100000.report.md',
    report: {
      status: passed ? 'passed' : 'failed-quality-guard',
      targets: {
        profile: 'maximum-performance',
        resolved_from: null,
        body_bits: 4.5,
        native_only: true,
        embeddings: 'int8',
        thresholds,
        max_repairs: 3,
        families: [],
      },
      source: {
        dir: '/srv/nano/models/tiny-llm',
        architecture: 'LlamaForCausalLM',
        bytes: 269_060_552,
        total_params: 134_515_008,
      },
      quality_before: { ppl: 21.3, top1_accuracy: 0.37, tokens_scored: 8176 },
      quality_after: passed ? q(0.089, 1.1, 0.85) : null,
      guard: { thresholds, kept: passed ? 1 : null, attempts },
      predicted_kl: 0.07,
      output_bytes: 91_000_000,
      effective_bits_file: 5.41,
      body_bits: 4.49,
      runtime: passed
        ? {
            native_tensors: 211,
            decoded_tensors: 0,
            runtime_weight_bytes: 92_000_000,
            formats: { q4g64: 180, q8g64: 31 },
          }
        : null,
      speed_before: passed
        ? {
            decode_tokens_per_second: 46.7,
            prefill_tokens_per_second: 436,
            ttft_seconds: 0.29,
            weight_bytes: 269_000_000,
          }
        : null,
      speed_after: passed
        ? {
            decode_tokens_per_second: 69.8,
            prefill_tokens_per_second: 302,
            ttft_seconds: 0.42,
            weight_bytes: 92_000_000,
          }
        : null,
      stages: [
        { stage: 'calibrate', seconds: 120.4, cpu_seconds: 230.1, resumed: true },
        { stage: 'quality_guard', seconds: 60.2, cpu_seconds: null, resumed: false },
      ],
      optimization_seconds: 754,
    },
  };
}

const optimizeJob = (state: Job['state'], extra: Partial<Job> = {}): Job => ({
  id: 'job-opt',
  kind: 'genome_optimize',
  state,
  progress: (4 + 0.37) / 11,
  message: 'calibrating layer 11 of 30',
  created_at: 1,
  started_at: 1,
  finished_at: null,
  cancel_requested: false,
  result: null,
  error: null,
  stage: { name: 'calibrate', index: 4, count: 11, fraction: 0.37 },
  ...extra,
});

function mockOptimize(
  optimize: (body: Body, n: number) => Response,
  routes: Record<string, unknown> = {},
) {
  const bodies: Body[] = [];
  connectMock(
    {
      '/api/v1/models': { models: lib.libraryModels },
      '/api/v1/genome/optimize': (_u: URL, init: RequestInit) => {
        const body = JSON.parse(String(init.body)) as Body;
        bodies.push(body);
        return optimize(body, bodies.length);
      },
      ...routes,
    },
    fx.readyFull,
  );
  return bodies;
}

/** Open a Radix Select by its label and pick an option. */
function choose(label: string | RegExp, option: string | RegExp) {
  const trigger = screen.getByRole('combobox', { name: label });
  fireEvent.pointerDown(trigger, { button: 0, ctrlKey: false, pointerType: 'mouse' });
  fireEvent.click(screen.getByRole('option', { name: option }));
}

const OPT_SOURCE = 'Модель для оптимизации (safetensors)';

describe('optimization form', () => {
  const base: OptimizeForm = {
    model: 'tiny-llm',
    profile: 'balanced',
    custom: DEFAULT_CUSTOM,
    calibration: '',
    evaluation: '',
    calibrationTokens: '',
    evaluationTokens: '',
    name: 'tiny-llm-balanced',
    displayName: '',
    destination: '',
    commercial: false,
  };

  it('omits empty optionals, sends custom only with the custom profile', () => {
    expect(validateOptimize(base).size).toBe(0);
    expect(optimizeBody(base)).toEqual({
      model: 'tiny-llm',
      profile: 'balanced',
      name: 'tiny-llm-balanced',
      commercial: false,
    });
    const custom = {
      ...base,
      profile: 'custom' as const,
      custom: { ...DEFAULT_CUSTOM, maxKl: '0,2' },
    };
    expect(optimizeBody(custom).custom).toEqual({
      target_bits: 4.5,
      max_kl: 0.2,
      max_ppl_ratio: 1.15,
      min_top1: 0.8,
      native_only: false,
      embeddings: 'int8',
    });
  });

  it('checks the limits: bits 2..16, ppl ≥ 1, top-1 ≤ 1, tokens, different texts', () => {
    const bad = validateOptimize({
      ...base,
      profile: 'custom',
      custom: { ...DEFAULT_CUSTOM, targetBits: '17', maxPplRatio: '0.9', minTop1: '1.5' },
      calibration: '/srv/t.txt',
      evaluation: '/srv/t.txt',
      calibrationTokens: '100',
      evaluationTokens: '70000',
      name: '.x',
    });
    expect([...bad].sort()).toEqual(
      [
        'calibrationTokens',
        'evaluationTokens',
        'maxPplRatio',
        'minTop1',
        'nameInvalid',
        'sameTexts',
        'targetBits',
      ].sort(),
    );
    // Custom targets are not checked for a fixed profile.
    expect(validateOptimize({ ...base, custom: { ...DEFAULT_CUSTOM, targetBits: 'x' } }).size).toBe(
      0,
    );
  });

  it('stage states follow the reported stage', () => {
    expect(stageStates(optimizeJob('running')).slice(3, 6)).toEqual(['done', 'current', 'pending']);
    expect(stageStates(optimizeJob('cancelled'))[4]).toBe('stopped');
    expect(stageStates(optimizeJob('succeeded')).every((s) => s === 'done')).toBe(true);
    expect(stageStates(optimizeJob('queued', { stage: null })).every((s) => s === 'pending')).toBe(
      true,
    );
  });
});

describe('Optimization screen — multi-stage optimization', () => {
  it('custom parameters appear only for the custom profile; each profile is described', async () => {
    mockOptimize(() => jsonResponse(optimizeJob('running'), 202));
    const { container } = renderB(<OptimizationView />);
    await screen.findByRole('combobox', { name: OPT_SOURCE });
    const card = container.querySelector('[data-profile="maximum-performance"]');
    expect(card).toHaveTextContent('4,5 бит тела');
    expect(card).toHaveTextContent('только int4/int8-ядра');
    expect(card).toHaveTextContent('86 против 257 МиБ');
    expect(card).toHaveTextContent('квантование, изменение весов, создание производной модели');
    expect(container.querySelector('[data-custom]')).toBeNull();
    expect(screen.queryByLabelText('Биты тела на вес')).toBeNull();

    choose('Профиль', 'balanced — баланс');
    expect(container.querySelector('[data-profile="balanced"]')).toHaveTextContent(
      'RAM как у bf16',
    );
    expect(container.querySelector('[data-custom]')).toBeNull();

    choose('Профиль', 'custom — свои цели');
    const custom = container.querySelector('[data-custom]') as HTMLElement;
    expect(custom).not.toBeNull();
    for (const label of [
      'Биты тела на вес',
      'Макс. KL',
      'Макс. рост перплексии (×)',
      'Мин. совпадение top-1',
      'Только нативные (int4/int8-ядра)',
    ]) {
      expect(within(custom).getByLabelText(label)).toBeInTheDocument();
    }
    expect(
      within(custom).getByRole('combobox', { name: 'Эмбеддинги и голова' }),
    ).toBeInTheDocument();
    // The default name follows the profile until the user edits it.
    expect(screen.getByLabelText('Идентификатор оптимизированной модели')).toHaveValue(
      'tiny-llm-custom',
    );

    choose('Профиль', 'auto — по свободной памяти');
    expect(container.querySelector('[data-custom]')).toBeNull();
  });

  it('submit sends the custom targets and server texts; field errors block sending', async () => {
    const bodies = mockOptimize(() => jsonResponse(optimizeJob('running'), 202), {
      '/api/v1/jobs/job-opt': optimizeJob('running'),
    });
    renderB(<OptimizationView />);
    await screen.findByRole('combobox', { name: OPT_SOURCE });
    choose('Профиль', 'custom — свои цели');
    fireEvent.change(screen.getByLabelText('Биты тела на вес'), { target: { value: '3,5' } });
    fireEvent.change(screen.getByLabelText('Макс. KL'), { target: { value: '0.2' } });
    fireEvent.change(screen.getByLabelText('Макс. рост перплексии (×)'), {
      target: { value: '1.2' },
    });
    fireEvent.change(screen.getByLabelText('Мин. совпадение top-1'), { target: { value: '0.7' } });
    fireEvent.click(screen.getByLabelText('Только нативные (int4/int8-ядра)'));
    choose('Эмбеддинги и голова', 'int4');
    fireEvent.change(screen.getByLabelText(/Текст калибровки/), {
      target: { value: '/srv/texts/test.txt' },
    });
    fireEvent.change(screen.getByLabelText(/Текст оценки/), {
      target: { value: '/srv/texts/test.txt' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Оптимизировать' }));
    expect(
      await screen.findAllByText('Калибровка и оценка должны быть разными файлами'),
    ).toHaveLength(2);
    expect(bodies).toEqual([]);

    fireEvent.change(screen.getByLabelText(/Текст калибровки/), {
      target: { value: '/srv/texts/train.txt' },
    });
    fireEvent.change(screen.getByLabelText('Токенов оценки'), { target: { value: '4096' } });
    fireEvent.click(screen.getByLabelText('Коммерческое использование оптимизированной модели'));
    fireEvent.click(screen.getByRole('button', { name: 'Оптимизировать' }));
    await waitFor(() => expect(bodies).toHaveLength(1));
    expect(bodies[0]).toEqual({
      model: 'tiny-llm',
      profile: 'custom',
      custom: {
        target_bits: 3.5,
        max_kl: 0.2,
        max_ppl_ratio: 1.2,
        min_top1: 0.7,
        native_only: true,
        embeddings: 'int4',
      },
      calibration: '/srv/texts/train.txt',
      evaluation: '/srv/texts/test.txt',
      evaluation_tokens: 4096,
      name: 'tiny-llm-custom',
      commercial: true,
      accept_license: false,
    });
  });

  it('409 → license dialog → retried with accept_license', async () => {
    const bodies = mockOptimize(
      (_b, n) =>
        n === 1 ? jsonResponse(license409, 409) : jsonResponse(optimizeJob('running'), 202),
      { '/api/v1/jobs/job-opt': optimizeJob('running') },
    );
    renderB(<OptimizationView />);
    await screen.findByRole('combobox', { name: OPT_SOURCE });
    fireEvent.click(screen.getByRole('button', { name: 'Оптимизировать' }));
    const dialog = await screen.findByRole('dialog');
    expect(bodies[0]).toEqual({
      model: 'tiny-llm',
      profile: 'maximum-performance',
      name: 'tiny-llm-maximum-performance',
      commercial: false,
      accept_license: false,
    });
    fireEvent.click(dialog.querySelector('#license-confirm-check')!);
    fireEvent.click(within(dialog).getByRole('button', { name: 'Принять и продолжить' }));
    await waitFor(() => expect(bodies).toHaveLength(2));
    expect(bodies[1]).toMatchObject({ profile: 'maximum-performance', accept_license: true });
  });

  it('progress shows the eleven stages, the current one with its share; cancel keeps the work dir', async () => {
    let cancelled = false;
    mockOptimize(() => jsonResponse(optimizeJob('running'), 202), {
      '/api/v1/jobs/job-opt': () =>
        jsonResponse(
          cancelled ? optimizeJob('cancelled', { finished_at: 3 }) : optimizeJob('running'),
        ),
      '/api/v1/jobs/job-opt/cancel': () => {
        cancelled = true;
        return jsonResponse(optimizeJob('running', { cancel_requested: true }));
      },
    });
    const { container } = renderB(<OptimizationView />);
    await screen.findByRole('combobox', { name: OPT_SOURCE });
    fireEvent.click(screen.getByRole('button', { name: 'Оптимизировать' }));

    const list = await waitFor(() => {
      const el = container.querySelector('[data-stages]');
      expect(el).not.toBeNull();
      return el as HTMLElement;
    });
    const stages = [...list.querySelectorAll('[data-stage]')];
    expect(stages.map((s) => s.getAttribute('data-stage'))).toEqual([
      'license',
      'analyze',
      'statistics',
      'baseline',
      'calibrate',
      'candidates',
      'sensitivity',
      'allocate',
      'encode',
      'quality_guard',
      'report',
    ]);
    expect(stages.map((s) => s.getAttribute('data-stage-state'))).toEqual([
      'done',
      'done',
      'done',
      'done',
      'current',
      'pending',
      'pending',
      'pending',
      'pending',
      'pending',
      'pending',
    ]);
    const current = list.querySelector('[aria-current="step"]') as HTMLElement;
    expect(current).toHaveTextContent('Калибровка');
    expect(current).toHaveTextContent('37 %');
    // Overall progress bar and the server's own status line (English, shown as is).
    expect(screen.getByRole('progressbar', { name: 'Прогресс задачи' })).toBeInTheDocument();
    expect(screen.getByText('calibrating layer 11 of 30')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Отменить' }));
    expect(await screen.findByText(/Рабочий каталог остался на сервере/)).toBeInTheDocument();
    expect(list.querySelector('[data-stage="calibrate"]')).toHaveAttribute(
      'data-stage-state',
      'stopped',
    );
  });

  it('a passed result: PASS verdict, metrics against thresholds, link to the registered model', async () => {
    useUi.setState({ section: 'optimization' });
    mockOptimize(() =>
      jsonResponse(
        optimizeJob('succeeded', { progress: 1, finished_at: 3, result: optimizeResult(true) }),
        202,
      ),
    );
    const { container } = renderB(<OptimizationView />);
    await screen.findByRole('combobox', { name: OPT_SOURCE });
    fireEvent.click(screen.getByRole('button', { name: 'Оптимизировать' }));
    const result = await waitFor(() => {
      const el = container.querySelector('[data-optimize-result="passed"]');
      expect(el).not.toBeNull();
      return el as HTMLElement;
    });
    const verdict = result.querySelector('[data-verdict]') as HTMLElement;
    expect(verdict).toHaveTextContent('Quality Guard: PASS');
    expect(verdict).toHaveTextContent('tiny-llm-maximum-performance');
    const kl = result.querySelector('[data-metric="kl"]') as HTMLElement;
    expect(kl).toHaveTextContent('0,089');
    expect(kl).toHaveTextContent('≤ 0,15');
    expect(kl).toHaveTextContent('в пределах');
    expect(result.querySelector('[data-metric="ppl"]')).toHaveTextContent('≤ 1,15');
    expect(result.querySelector('[data-metric="top1"]')).toHaveTextContent('≥ 0,8');
    expect(result).toHaveTextContent('5,41');
    expect(result).toHaveTextContent('4,49 (цель 4,5)');
    expect(result).toHaveTextContent('нативно 211 · декодировано 0');
    expect(result).toHaveTextContent('decode +49 %');
    expect(result).toHaveTextContent(/Всего \d/);
    expect(result.querySelector('[data-timing="calibrate"]')).toHaveTextContent(
      'из прошлого запуска',
    );
    const attempts = result.querySelector('[data-table="attempts"]') as HTMLElement;
    expect(within(attempts).getAllByRole('row')).toHaveLength(3);
    expect(within(attempts).getByText('mean KL 0.21 > 0.15')).toBeInTheDocument();
    expect(within(attempts).getByText('сохранена')).toBeInTheDocument();
    expect(result).toHaveTextContent(
      '/data/optimize/reports/tiny-llm-maximum-performance-1765100000.report.md',
    );
    fireEvent.click(within(result).getByRole('button', { name: 'Открыть «Мои модели»' }));
    expect(useUi.getState().section).toBe('models');
  });

  it('a failed Quality Guard says nothing was registered and shows the last attempt', async () => {
    mockOptimize(() =>
      jsonResponse(
        optimizeJob('succeeded', { progress: 1, finished_at: 3, result: optimizeResult(false) }),
        202,
      ),
    );
    const { container } = renderB(<OptimizationView />);
    await screen.findByRole('combobox', { name: OPT_SOURCE });
    fireEvent.click(screen.getByRole('button', { name: 'Оптимизировать' }));
    const result = await waitFor(() => {
      const el = container.querySelector('[data-optimize-result="failed"]');
      expect(el).not.toBeNull();
      return el as HTMLElement;
    });
    const verdict = result.querySelector('[data-verdict]') as HTMLElement;
    expect(verdict).toHaveTextContent('Quality Guard: FAIL');
    expect(verdict).toHaveTextContent('ничего не зарегистрировано');
    expect(verdict.querySelector('[data-last-attempt]')).toHaveTextContent(
      'Последняя попытка 1: KL 0,38, ppl × 1,47, top-1 0,68',
    );
    expect(result.querySelector('[data-metric="kl"]')).toHaveTextContent('за порогом');
    expect(within(result).queryByRole('button', { name: 'Открыть «Мои модели»' })).toBeNull();
    expect(
      within(result).getByText('mean KL 0.41 > 0.15; ppl ratio 1.52 > 1.15'),
    ).toBeInTheDocument();
    expect(result).toHaveTextContent('Замера скорости в отчёте нет.');
  });

  it('in English and Kazakh the optimization result has no Russian text', async () => {
    for (const locale of ['en', 'kk'] as const) {
      setLocale(locale);
      mockOptimize(() =>
        jsonResponse(
          optimizeJob('succeeded', { progress: 1, finished_at: 3, result: optimizeResult(false) }),
          202,
        ),
      );
      const { container, unmount } = renderB(<OptimizationView />);
      await waitFor(() => expect(container.querySelector('[data-optimize-form]')).not.toBeNull());
      const submit = container.querySelector(
        '[data-optimize-form] button[type="submit"]',
      ) as HTMLElement;
      fireEvent.click(submit);
      await waitFor(() =>
        expect(container.querySelector('[data-optimize-result="failed"]')).not.toBeNull(),
      );
      const text = container.textContent ?? '';
      if (locale === 'en') expect(text).not.toMatch(/[А-Яа-яЁё]/);
      else expect(text).not.toMatch(/Модель для|Последняя|попытка|Калибровка|ничего/);
      unmount();
      stopConnectionPolling();
    }
    setLocale('ru');
  });
});
