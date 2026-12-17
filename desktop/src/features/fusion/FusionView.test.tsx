import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import type { ReactElement } from 'react';
import { afterEach, describe, expect, it } from 'vitest';

import type { FusionAnalyzeBody, FusionMergeBody } from '../../api/platform';
import { stopConnectionPolling, useConnection } from '../../daemon/store';
import { setLocale } from '../../shared/lib/i18n';
import { ConfirmProvider } from '../../shared/ui/confirm-dialog';
import { TooltipProvider } from '../../shared/ui/tooltip';
import * as fx from '../../test/fixtures';
import * as hf from '../../test/fixtures-hw-fusion';
import { connectMock, jsonResponse, type Route } from '../../test/mock-api';
import { license409, licenseForbidden } from '../../test/platform-fixtures';
import { FusionView } from './FusionView';
import { buildMergeBody, defaultForm, mergeInputs, structuralIssue } from './merge-body';

afterEach(() => {
  stopConnectionPolling();
  useConnection.setState({ client: null, phase: 'init' });
});

function renderView(ui: ReactElement = <FusionView />) {
  return render(
    <ConfirmProvider>
      <TooltipProvider>{ui}</TooltipProvider>
    </ConfirmProvider>,
  );
}

const json = (init: RequestInit) => JSON.parse(String(init.body)) as unknown;

function connect(extra: Record<string, Route | unknown> = {}, report = hf.fusionReport) {
  const analyzed: FusionAnalyzeBody[] = [];
  connectMock(
    {
      '/api/v1/models': { models: hf.fusionModels },
      '/api/v1/fusion/analyze': ((_u, init) => {
        analyzed.push(json(init) as FusionAnalyzeBody);
        return jsonResponse(report);
      }) as Route,
      '/api/v1/license/evaluate': ((_u, init) => {
        const b = json(init) as { operation: 'merge' | 'create_derivative' };
        return jsonResponse(hf.licenseEvaluation({ ...hf.mergeLicense, operation: b.operation }));
      }) as Route,
      ...extra,
    },
    fx.readyFull,
  );
  return analyzed;
}

/** Open a Radix Select by its label and pick an option. */
function choose(label: string | RegExp, option: string | RegExp) {
  const trigger = screen.getByRole('combobox', { name: label });
  fireEvent.pointerDown(trigger, { button: 0, ctrlKey: false, pointerType: 'mouse' });
  fireEvent.click(screen.getByRole('option', { name: option }));
}

async function pickAndAnalyze(ids: string[], base?: string) {
  await screen.findByText('Qwen A');
  for (const id of ids) {
    const row = document.querySelector(`[data-model="${id}"]`) as HTMLElement;
    fireEvent.click(within(row).getByRole('checkbox'));
  }
  if (base) choose('Базовая модель', base);
  fireEvent.click(screen.getByRole('button', { name: 'Проверить совместимость' }));
  await waitFor(() => expect(document.querySelector('[data-fusion-report]')).not.toBeNull());
}

describe('merge body (pure)', () => {
  it('a separate base is excluded from the inputs and per-input weights', () => {
    const form = { ...defaultForm(), method: 'ties' as const, name: 'qwen-merged' };
    form.weights = { 'qwen-a': '0.7', 'qwen-b': '0.3' };
    const { body, errors } = buildMergeBody(['qwen-a', 'qwen-b', 'qwen-base'], 'qwen-base', form);
    expect(errors).toEqual({});
    expect(body).toMatchObject({
      models: ['qwen-a', 'qwen-b'],
      base: 'qwen-base',
      method: { method: 'ties', weights: [0.7, 0.3], density: 0.5, lambda: 1 },
      name: 'qwen-merged',
      seed: 0,
    });
  });

  it('methods without a base take every selected model and send no base', () => {
    expect(mergeInputs(['a', 'b'], 'b', 'linear')).toEqual({ models: ['a', 'b'], base: null });
    const form = { ...defaultForm(), method: 'slerp' as const, name: 'x' };
    const { body } = buildMergeBody(['a', 'b'], 'b', form);
    expect(body).not.toHaveProperty('base');
    expect(body?.method).toEqual({ method: 'slerp', t: 0.5 });
  });

  it('slerp needs exactly two inputs; base methods need a base', () => {
    expect(structuralIssue(['a', 'b', 'c'], null, 'slerp')).toEqual({
      key: 'why.slerpTwo',
      vars: { count: 3 },
    });
    expect(structuralIssue(['a', 'b'], null, 'slerp')).toBeNull();
    expect(structuralIssue(['a', 'b'], null, 'ties')?.key).toBe('why.needsBase');
    const { body, errors } = buildMergeBody(['a', 'b', 'c'], null, {
      ...defaultForm(),
      method: 'slerp',
      name: 'x',
    });
    expect(body).toBeNull();
    expect(errors.method?.key).toBe('why.slerpTwo');
  });

  it('validates the ranges from the API types', () => {
    const { errors } = buildMergeBody(['a', 'b'], 'b', {
      ...defaultForm(),
      method: 'dare',
      drop: '1',
      lambda: '11',
      weights: { a: '-1' },
      name: '.bad',
    });
    expect(errors.drop).toEqual({ key: 'err.range', vars: { min: 0, max: 0.999 } });
    expect(errors.lambda?.key).toBe('err.range');
    expect(errors['weight:a']?.key).toBe('err.range');
    expect(errors.name?.key).toBe('err.name');
  });

  it('passthrough slices index into the inputs', () => {
    const { body } = buildMergeBody(['a', 'b'], null, {
      ...defaultForm(),
      method: 'passthrough',
      slices: [
        { model: 'a', start: '0', end: '12' },
        { model: 'b', start: '12', end: '24' },
      ],
      nonLayerFrom: 'b',
      name: 'stack',
    });
    expect(body?.method).toEqual({
      method: 'passthrough',
      slices: [
        { model: 0, start: 0, end: 12 },
        { model: 1, start: 12, end: 24 },
      ],
      non_layer_from: 1,
    });
  });
});

describe('Fusion screen', () => {
  it('lists non-safetensors models as not mergeable and renders the analysis', async () => {
    const analyzed = connect();
    renderView();
    await screen.findByText('Qwen A');
    expect(
      screen.getByText('формат gguf: сливаются только safetensors-модели'),
    ).toBeInTheDocument();
    await pickAndAnalyze(['qwen-a', 'qwen-b', 'qwen-base'], 'qwen-base');
    expect(analyzed[0]).toEqual({
      models: ['qwen-a', 'qwen-b', 'qwen-base'],
      base: 'qwen-base',
      similarity: true,
    });
    // Blocker with the methods it blocks, warning, compatible methods.
    const blocker = document.querySelector('[data-issue="slerp_needs_two"]') as HTMLElement;
    expect(blocker).toHaveTextContent('SLERP merges exactly two models');
    expect(blocker).toHaveTextContent('Блокирует: SLERP');
    expect(document.querySelector('[data-issue="tokenizer_specials_differ"]')).not.toBeNull();
    const methods = document.querySelector('[data-compatible-methods]') as HTMLElement;
    expect(methods).toHaveTextContent('TIES');
    expect(methods).toHaveTextContent('DARE-TIES');
    // Similarity is labelled as measured from a sample.
    expect(screen.getByText('по выборке')).toBeInTheDocument();
    expect(document.querySelector('[data-pair="2-0"]')).toHaveTextContent('общая база');
    // SLERP is unavailable, with the reason visible.
    expect(document.querySelector('[data-method-unavailable="slerp"]')).toHaveTextContent(
      'нужно ровно 2 входа (сейчас 3)',
    );
  });

  it('runs a TIES merge with the base outside the per-input weights', async () => {
    const merges: FusionMergeBody[] = [];
    connect({
      '/api/v1/fusion/merge': ((_u, init) => {
        merges.push(json(init) as FusionMergeBody);
        return jsonResponse(hf.mergeJobQueued, 202);
      }) as Route,
      '/api/v1/jobs/job-merge-1': hf.mergeJobDone,
    });
    renderView();
    await pickAndAnalyze(['qwen-a', 'qwen-b', 'qwen-base'], 'qwen-base');
    choose('Метод', 'TIES');
    expect(screen.getByText(/База: qwen-base — отдельная модель/)).toBeInTheDocument();
    const perModel = document.querySelector('[data-per-model]') as HTMLElement;
    expect(within(perModel).queryByText('qwen-base')).toBeNull();
    fireEvent.change(screen.getByLabelText(/^qwen-a/), { target: { value: '0.7' } });
    fireEvent.change(screen.getByLabelText('Id новой модели'), {
      target: { value: 'qwen-merged' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Запустить слияние' }));
    await waitFor(() => expect(merges).toHaveLength(1));
    expect(merges[0]).toMatchObject({
      models: ['qwen-a', 'qwen-b'],
      base: 'qwen-base',
      method: { method: 'ties', weights: [0.7, 1], density: 0.5, lambda: 1 },
      name: 'qwen-merged',
    });
    expect(merges[0]).not.toHaveProperty('accept_license');
    // Result: registered model, validation, files with hashes.
    expect(await screen.findByText('Модель зарегистрирована', {}, { timeout: 3000 })).toBeVisible();
    const result = document.querySelector('[data-merge-result]') as HTMLElement;
    expect(within(result).getAllByText('qwen-merged').length).toBeGreaterThan(0);
    expect(within(result).getByText('lm_head.weight')).toBeInTheDocument();
    expect(within(result).getByText('cd'.repeat(32))).toBeInTheDocument();
    expect(within(result).getByText('пройдена')).toBeInTheDocument();
    expect(
      within(result).getByRole('button', { name: 'Открыть «Мои модели»' }),
    ).toBeInTheDocument();
    // The job card says there is no intermediate progress.
    expect(screen.getByText(/нет промежуточного прогресса/)).toBeInTheDocument();
  });

  it('SLERP is offered for exactly two models', async () => {
    connect({}, hf.fusionReportPair);
    renderView();
    await pickAndAnalyze(['qwen-a', 'qwen-b']);
    expect(document.querySelector('[data-method-unavailable="slerp"]')).toBeNull();
    choose('Метод', 'SLERP');
    expect(screen.getByLabelText(/^t, от 0 до 1/)).toHaveValue('0.5');
  });

  it('409 opens the license dialog and repeats the merge with accept_license', async () => {
    const merges: FusionMergeBody[] = [];
    connect({
      '/api/v1/fusion/merge': ((_u, init) => {
        const b = json(init) as FusionMergeBody;
        merges.push(b);
        return b.accept_license
          ? jsonResponse(hf.mergeJobQueued, 202)
          : jsonResponse(license409, 409);
      }) as Route,
      '/api/v1/jobs/job-merge-1': hf.mergeJobDone,
    });
    renderView();
    await pickAndAnalyze(['qwen-a', 'qwen-b']);
    fireEvent.change(screen.getByLabelText('Id новой модели'), { target: { value: 'linear-1' } });
    fireEvent.click(screen.getByRole('button', { name: 'Запустить слияние' }));
    expect(await screen.findByText('Подтвердите условия лицензии')).toBeInTheDocument();
    expect(merges).toHaveLength(1);
    fireEvent.click(
      screen.getByRole('checkbox', {
        name: 'Я прочитал(а) условия и принимаю их для этой операции',
      }),
    );
    fireEvent.click(screen.getByRole('button', { name: 'Принять и продолжить' }));
    await waitFor(() => expect(merges).toHaveLength(2));
    expect(merges[1]).toMatchObject({ accept_license: true, models: ['qwen-a', 'qwen-b'] });
    expect(merges[1]).not.toHaveProperty('base');
    expect(await screen.findByText('Модель зарегистрирована', {}, { timeout: 3000 })).toBeVisible();
  });

  it('403 with a license shows the forbidden verdict in the form', async () => {
    connect({
      '/api/v1/fusion/merge': (() =>
        jsonResponse(
          {
            error: { ...license409.error, code: 'permission_denied', message: 'forbidden' },
            license: licenseForbidden,
          },
          403,
        )) as Route,
    });
    renderView();
    await pickAndAnalyze(['qwen-a', 'qwen-b']);
    fireEvent.change(screen.getByLabelText('Id новой модели'), { target: { value: 'x1' } });
    fireEvent.click(screen.getByRole('button', { name: 'Запустить слияние' }));
    expect(await screen.findByText('Лицензия запрещает операцию')).toBeInTheDocument();
  });

  it('shows client-side range errors without calling the API', async () => {
    let called = false;
    connect({
      '/api/v1/fusion/merge': (() => {
        called = true;
        return jsonResponse(hf.mergeJobQueued, 202);
      }) as Route,
    });
    renderView();
    await pickAndAnalyze(['qwen-a', 'qwen-b']);
    fireEvent.change(screen.getByLabelText(/^qwen-a/), { target: { value: '500' } });
    fireEvent.click(screen.getByRole('button', { name: 'Запустить слияние' }));
    expect(await screen.findByText('От -100 до 100')).toBeInTheDocument();
    expect(screen.getByText('Укажите id')).toBeInTheDocument();
    expect(called).toBe(false);
  });

  it('English has no Cyrillic', async () => {
    setLocale('en');
    connect({}, hf.fusionReport);
    renderView();
    await screen.findByText('Qwen A');
    for (const id of ['qwen-a', 'qwen-b', 'qwen-base']) {
      const row = document.querySelector(`[data-model="${id}"]`) as HTMLElement;
      fireEvent.click(within(row).getByRole('checkbox'));
    }
    fireEvent.click(screen.getByRole('button', { name: 'Check compatibility' }));
    await waitFor(() => expect(document.querySelector('[data-fusion-report]')).not.toBeNull());
    await screen.findByText('License: merge');
    await waitFor(() =>
      expect(document.querySelectorAll('[data-license-combined]').length).toBe(2),
    );
    expect(document.body.textContent).not.toMatch(/[А-Яа-яЁё]/);
  });
});
