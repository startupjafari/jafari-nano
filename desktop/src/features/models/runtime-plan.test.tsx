import { act, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';

import type { CompatibilityReport, ModelDetail, RuntimePlan } from '../../api/types';
import { stopConnectionPolling, useConnection } from '../../daemon/store';
import { bytes } from '../../lib/format';
import { setLocale } from '../../shared/lib/i18n';
import { ConfirmProvider } from '../../shared/ui/confirm-dialog';
import { TooltipProvider } from '../../shared/ui/tooltip';
import * as fx from '../../test/fixtures';
import * as lib from '../../test/fixtures-library';
import { connectMock } from '../../test/mock-api';
import { ModelDetailDialog } from './ModelDetailDialog';

afterEach(() => {
  stopConnectionPolling();
  useConnection.setState({ phase: 'init', client: null, ready: null, health: null, error: null });
});

const plan: RuntimePlan = {
  weights_bytes: 301_989_888,
  native_tensors: 210,
  decoded_tensors: 62,
  decoded_codecs: ['vq', 'nf4'],
  formats: [
    { format: 'q4g32', tensors: 196, bytes: 220_200_960 },
    { format: 'bf16', tensors: 14, bytes: 56_623_104 },
    { format: 'f32-vector', tensors: 62, bytes: 25_165_824 },
  ],
  peak_load_bytes: 402_653_184,
  kv_bytes_per_token: 73_728,
  kv_dtype: 'f32',
};

function compat(runtimePlan: RuntimePlan | null | undefined): CompatibilityReport {
  return {
    model: 'tiny-llm-rtn-q4',
    compatible: true,
    backend: 'nano_runtime',
    runtime: null,
    device: 'cpu',
    required_ram_bytes: 512 * 2 ** 20,
    available_ram_bytes: 8 * 2 ** 30,
    required_vram_bytes: 0,
    available_vram_bytes: 0,
    footprint: {
      weights_bytes: 301_989_888,
      kv_bytes: 1,
      compute_bytes: 1,
      overhead_bytes: 1,
      vram_bytes: 0,
      confidence: 'estimate',
    },
    blockers: [],
    warnings: [],
    recommended: null,
    ...(runtimePlan === undefined ? {} : { runtime_plan: runtimePlan }),
  };
}

function open(detail: ModelDetail) {
  connectMock(
    {
      '/api/v1/models/tiny-llm-rtn-q4': detail,
      '/api/v1/genome/inspect/tiny-llm-rtn-q4': lib.genomeInspect,
    },
    fx.readyFull,
  );
  return render(
    <ConfirmProvider>
      <TooltipProvider>
        <ModelDetailDialog id="tiny-llm-rtn-q4" onClose={() => {}} />
      </TooltipProvider>
    </ConfirmProvider>,
  );
}

describe('model detail: runtime plan', () => {
  it('shows weights, tensors, codecs, KV, peak and the per-format table', async () => {
    open({ ...lib.jngDetail, compatibility: compat(plan) });
    const block = await screen.findByRole('group', {
      name: 'План размещения весов во встроенном рантайме',
    });
    expect(within(block).getByText('План рантайма')).toBeInTheDocument();
    expect(within(block).getByText(bytes(plan.weights_bytes))).toBeInTheDocument();
    expect(
      within(block).getByText('как в файле: 210 · декодируются при загрузке: 62'),
    ).toBeInTheDocument();
    expect(within(block).getByText('vq, nf4')).toBeInTheDocument();
    expect(within(block).getByText(`${bytes(73_728)} · f32`)).toBeInTheDocument();
    expect(within(block).getByText(bytes(plan.peak_load_bytes))).toBeInTheDocument();
    const rows = block.querySelectorAll('[data-plan-format]');
    expect([...rows].map((r) => r.getAttribute('data-plan-format'))).toEqual([
      'q4g32',
      'bf16',
      'f32-vector',
    ]);
    expect(rows[0]).toHaveTextContent('196');
    expect(rows[0]).toHaveTextContent(bytes(220_200_960));
  });

  it('an unknown peak and no decoded codecs are said, not hidden', async () => {
    open({
      ...lib.jngDetail,
      compatibility: compat({ ...plan, peak_load_bytes: null, decoded_codecs: [] }),
    });
    const block = await screen.findByRole('group', {
      name: 'План размещения весов во встроенном рантайме',
    });
    expect(within(block).getByText('неизвестно')).toBeInTheDocument();
    expect(within(block).getByText('нет')).toBeInTheDocument();
  });

  it('no block for llama-server / OpenAI backends (null or absent plan)', async () => {
    open({ ...lib.jngDetail, compatibility: compat(null) });
    await screen.findByText('Совместимость');
    expect(document.querySelector('[data-runtime-plan]')).toBeNull();
  });

  it('in English and Kazakh', async () => {
    act(() => setLocale('en'));
    const { unmount } = open({ ...lib.jngDetail, compatibility: compat(plan) });
    const block = await screen.findByRole('group', {
      name: 'Weight placement plan of the built-in runtime',
    });
    expect(within(block).getByText('as stored: 210 · decoded at load: 62')).toBeInTheDocument();
    expect(within(block).getByText('KV per token')).toBeInTheDocument();
    unmount();
    stopConnectionPolling();
    act(() => setLocale('kk'));
    open({ ...lib.jngDetail, compatibility: compat(plan) });
    await waitFor(() =>
      expect(
        screen.getByRole('group', {
          name: 'Кіріктірілген орындау ортасындағы салмақтарды орналастыру жоспары',
        }),
      ).toBeInTheDocument(),
    );
    expect(screen.getByText('Орындау ортасының жоспары')).toBeInTheDocument();
  });
});
