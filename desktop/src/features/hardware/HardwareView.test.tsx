import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';

import { stopConnectionPolling, useConnection } from '../../daemon/store';
import { setLocale } from '../../shared/lib/i18n';
import { ConfirmProvider } from '../../shared/ui/confirm-dialog';
import { TooltipProvider } from '../../shared/ui/tooltip';
import * as fx from '../../test/fixtures';
import * as hf from '../../test/fixtures-hw-fusion';
import { connectMock, jsonResponse, type Route } from '../../test/mock-api';
import { HardwareView } from './HardwareView';

afterEach(() => {
  stopConnectionPolling();
  useConnection.setState({ client: null, phase: 'init' });
});

function renderView() {
  return render(
    <ConfirmProvider>
      <TooltipProvider>
        <HardwareView />
      </TooltipProvider>
    </ConfirmProvider>,
  );
}

function connect(extra: Record<string, Route | unknown> = {}) {
  const reports: URL[] = [];
  const recommends: URL[] = [];
  connectMock(
    {
      '/api/v1/hardware': fx.hardware,
      '/api/v1/system': fx.system,
      '/api/v1/runtimes': fx.runtimes,
      '/api/v1/models': { models: fx.models },
      '/api/v1/hardware/report': ((url) => {
        reports.push(url);
        if (url.searchParams.get('bandwidth') === 'true')
          return jsonResponse(hf.hardwareReportWithBandwidth);
        const disk = url.searchParams.get('disk');
        if (disk)
          return jsonResponse({
            ...hf.hardwareReport,
            storage_read_test: {
              kind: 'measured',
              dir: disk,
              file_bytes: 256 * 1024 ** 2,
              block_bytes: 1024 ** 2,
              write_mb_per_s: 1450,
              read_mb_per_s: 2900,
              write_ms: 176,
              read_ms: 88,
              cache: 'probably_cold',
              label: 'probably cold',
              method: 'O_DIRECT read after fsync',
              notes: [],
            },
          });
        return jsonResponse(hf.hardwareReport);
      }) as Route,
      '/api/v1/hardware/recommend': ((url) => {
        recommends.push(url);
        return jsonResponse(hf.recommend);
      }) as Route,
      ...extra,
    },
    fx.readyFull,
  );
  return { reports, recommends };
}

async function openReport() {
  fireEvent.click(await screen.findByRole('button', { name: 'Подробный отчёт' }));
  await waitFor(() => expect(document.querySelector('[data-hardware-report]')).not.toBeNull());
}

describe('Hardware screen', () => {
  it('overview keeps the snapshot tiles and panels', async () => {
    connect();
    renderView();
    await screen.findByText('Процессор');
    expect(screen.getByText('Класс устройства')).toBeInTheDocument();
    expect(screen.getByText('Профиль и лимиты')).toBeInTheDocument();
  });

  it('detailed report renders caches, ISA, volumes, NUMA and accelerators', async () => {
    const { reports } = connect();
    renderView();
    await openReport();
    expect(reports[0]!.search).toBe('');
    expect(document.querySelector('[data-cache-level="1"]')).toHaveTextContent('L1');
    expect(document.querySelector('[data-cache-level="3"]')).toHaveTextContent(/^L3.*16/);
    expect(screen.getByText(/Неизвестно .*amx/)).toBeInTheDocument();
    const backup = document.querySelector('[data-volume="/mnt/backup"]') as HTMLElement;
    expect(backup).toHaveTextContent('HDD');
    expect(backup).toHaveTextContent('только чтение');
    expect(backup).toHaveTextContent('съёмный');
    expect(document.querySelector('[data-volume="/"]')).toHaveTextContent('NVMe');
    expect(screen.getByText('0-7')).toBeInTheDocument();
    expect(screen.getByText('AMD XDNA')).toBeInTheDocument();
    expect(screen.getByText('не используется движком')).toBeInTheDocument();
    expect(
      screen.getByText('Пропускная способность памяти не измерялась.', { exact: false }),
    ).toBeInTheDocument();
  });

  it('the bandwidth button asks for ?bandwidth=true and shows a measured result', async () => {
    const { reports } = connect();
    renderView();
    await openReport();
    fireEvent.click(screen.getByRole('button', { name: 'Измерить пропускную способность' }));
    const bw = await waitFor(() => {
      const el = document.querySelector('[data-bandwidth]');
      expect(el).not.toBeNull();
      return el as HTMLElement;
    });
    expect(reports.at(-1)!.searchParams.get('bandwidth')).toBe('true');
    expect(within(bw).getByText('измерено')).toBeInTheDocument();
    expect(bw).toHaveTextContent(/41,2 ГБ\/с/);
    expect(bw).toHaveTextContent('собран без оптимизаций');
  });

  it('the disk test is confirmed first and sends ?disk=', async () => {
    const { reports } = connect();
    renderView();
    await openReport();
    fireEvent.change(screen.getByLabelText('Каталог для теста'), {
      target: { value: '/srv/models' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Запустить тест' }));
    expect(await screen.findByText('Запустить тест диска?')).toBeInTheDocument();
    const before = reports.length;
    fireEvent.click(screen.getByRole('button', { name: 'Запустить' }));
    const res = await waitFor(() => {
      const el = document.querySelector('[data-disk-result]');
      expect(el).not.toBeNull();
      return el as HTMLElement;
    });
    expect(reports.length).toBe(before + 1);
    expect(reports.at(-1)!.searchParams.get('disk')).toBe('/srv/models');
    expect(res).toHaveTextContent('вероятно холодный');
  });

  it('the recommendation labels every estimate', async () => {
    const { recommends } = connect();
    renderView();
    fireEvent.click(await screen.findByRole('button', { name: 'Рекомендации по моделям' }));
    const trigger = await screen.findByRole('combobox', { name: 'Модель' });
    fireEvent.pointerDown(trigger, { button: 0, ctrlKey: false, pointerType: 'mouse' });
    fireEvent.click(screen.getByRole('option', { name: /Qwen3\.5 2B/ }));
    fireEvent.change(screen.getByLabelText('Контекст, токенов'), { target: { value: '8192' } });
    fireEvent.click(screen.getByRole('button', { name: 'Рассчитать' }));
    const rec = await waitFor(() => {
      const el = document.querySelector('[data-recommendation]');
      expect(el).not.toBeNull();
      return el as HTMLElement;
    });
    expect(recommends[0]!.searchParams.get('model')).toBe('qwen3.5-2b-q4');
    expect(recommends[0]!.searchParams.get('context')).toBe('8192');
    expect(within(rec).getAllByText('оценка').length).toBeGreaterThanOrEqual(6);
    expect(rec).toHaveTextContent('в RAM');
    expect(rec).toHaveTextContent('assumed storage read speed / weight bytes');
    expect(rec).toHaveTextContent('Не оценивается без замера пропускной способности памяти');
    expect(rec).toHaveTextContent(/не измеряет пропускную способность памяти/);
    expect(document.querySelector('[data-precision="int4"]')).toHaveTextContent('нативные');
  });

  it('rejects a context below 256 without calling the API', async () => {
    const { recommends } = connect();
    renderView();
    fireEvent.click(await screen.findByRole('button', { name: 'Рекомендации по моделям' }));
    const trigger = await screen.findByRole('combobox', { name: 'Модель' });
    fireEvent.pointerDown(trigger, { button: 0, ctrlKey: false, pointerType: 'mouse' });
    fireEvent.click(screen.getByRole('option', { name: /Qwen3\.5 2B/ }));
    fireEvent.change(screen.getByLabelText('Контекст, токенов'), { target: { value: '100' } });
    fireEvent.click(screen.getByRole('button', { name: 'Рассчитать' }));
    expect(await screen.findByText('Целое число от 256')).toBeInTheDocument();
    expect(recommends).toHaveLength(0);
  });

  it('English has no Cyrillic on the overview and the report', async () => {
    setLocale('en');
    connect();
    renderView();
    await screen.findByText('Processor');
    expect(screen.getByText('Device class')).toBeInTheDocument();
    await waitFor(() => expect(screen.queryAllByRole('status')).toHaveLength(0));
    expect(document.body.textContent).not.toMatch(/[А-Яа-яЁё]/);
    fireEvent.click(screen.getByRole('button', { name: 'Detailed report' }));
    await waitFor(() => expect(document.querySelector('[data-hardware-report]')).not.toBeNull());
    expect(document.body.textContent).not.toMatch(/[А-Яа-яЁё]/);
  });
});
