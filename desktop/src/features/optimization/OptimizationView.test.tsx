import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import type { ReactElement } from 'react';
import { afterEach, describe, expect, it } from 'vitest';

import type { Job } from '../../api/types';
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

afterEach(() => {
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
  it('offers only safetensors sources and says the full pipeline comes later, with no controls', async () => {
    mock(() => jsonResponse(convertJob, 202));
    const { container } = renderB(<OptimizationView />);
    const source = await screen.findByRole('combobox', { name: 'Исходная модель (safetensors)' });
    expect(source).toHaveTextContent('Tiny LLM 0.5B');
    fireEvent.keyDown(source, { key: 'Enter' });
    const options = await screen.findAllByRole('option');
    expect(options.map((o) => o.textContent)).toEqual(['Tiny LLM 0.5B']);
    fireEvent.keyDown(options[0]!, { key: 'Escape' });
    const later = container.querySelector('[data-coming-later]');
    expect(later).toHaveTextContent('Quality Guard');
    expect(later).toHaveTextContent('позже');
    expect(later!.querySelector('button, input, [role="combobox"]')).toBeNull();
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
