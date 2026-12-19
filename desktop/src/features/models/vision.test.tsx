import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import type { ReactElement } from 'react';
import { afterEach, describe, expect, it } from 'vitest';

import { NanoApiError, describeError } from '../../api/errors';
import type { ModelStatus } from '../../api/types';
import { stopConnectionPolling, useConnection } from '../../daemon/store';
import { setLocale } from '../../shared/lib/i18n';
import { TooltipProvider } from '../../shared/ui/tooltip';
import * as fx from '../../test/fixtures';
import { connectMock, jsonResponse } from '../../test/mock-api';
import { VisionBadge, VisionPanel } from './Vision';

afterEach(() => {
  setLocale('ru');
  stopConnectionPolling();
  useConnection.setState({ phase: 'init', client: null, ready: null, health: null, error: null });
});

const base = fx.models[0]!;

function withVision(enabled: boolean, accepts: boolean, reason: string | null = null): ModelStatus {
  return {
    ...base,
    capabilities: { vision: accepts },
    vision: {
      projector: 'mmproj-F16.gguf',
      projector_bytes: 204_987_232,
      enabled,
      globally_enabled: reason !== 'disabled_globally',
      reload_required: false,
      reason: reason as never,
    },
  };
}

const renderT = (ui: ReactElement) => render(<TooltipProvider>{ui}</TooltipProvider>);

describe('Vision in Models', () => {
  it('shows no badge without a projector and an on/off badge with one', () => {
    const { container, rerender } = renderT(<VisionBadge m={base} />);
    expect(container.querySelector('[data-vision]')).toBeNull();
    rerender(
      <TooltipProvider>
        <VisionBadge m={withVision(true, true)} />
      </TooltipProvider>,
    );
    expect(screen.getByText('Зрение')).toBeInTheDocument();
    expect(container.querySelector('[data-vision="on"]')).not.toBeNull();
    rerender(
      <TooltipProvider>
        <VisionBadge m={withVision(true, false, 'disabled_globally')} />
      </TooltipProvider>,
    );
    expect(screen.getByText('Зрение выкл.')).toBeInTheDocument();
  });

  it('switches vision off through the API and reports the unload', async () => {
    const calls: unknown[] = [];
    connectMock(
      {
        [`/api/v1/models/${base.record.spec.id}/vision`]: (_u: URL, init: RequestInit) => {
          calls.push(JSON.parse(String(init.body)));
          return jsonResponse({ ...withVision(false, false, 'disabled'), unloaded: true });
        },
      },
      fx.readyFull,
    );
    let changed = 0;
    renderT(<VisionPanel m={withVision(true, true)} onChanged={() => (changed += 1)} />);
    const sw = screen.getByRole('switch', { name: 'Принимать изображения' });
    expect(sw).toHaveAttribute('aria-checked', 'true');
    fireEvent.click(sw);
    await waitFor(() => expect(changed).toBe(1));
    expect(calls).toEqual([{ enabled: false }]);
  });

  it('localizes vision errors from their reason code', () => {
    const e = NanoApiError.fromWire(
      {
        code: 'invalid_input',
        message: 'invalid input: model "m" does not accept images…',
        reason: {
          code: 'vision.model_without_vision',
          message: 'model "m" does not accept images…',
          params: { model: 'm' },
        },
      },
      400,
    );
    setLocale('kk');
    expect(describeError(e)).toContain('«m» моделі суреттерді қабылдамайды');
    setLocale('ru');
    expect(describeError(e)).toContain('модель «m» не принимает изображения');
    setLocale('en');
    expect(describeError(e)).toBe(
      'model "m" does not accept images: it has no vision projector (mmproj); choose a model with vision',
    );
  });
});
