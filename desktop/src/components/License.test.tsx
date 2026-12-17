import { useState } from 'react';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

import { NanoApiError } from '../api/errors';
import { withLicenseConfirmation } from '../api/license';
import { setLocale } from '../shared/lib/i18n';
import { Button } from '../shared/ui/button';
import { licenseRequiresConfirmation } from '../test/platform-fixtures';
import { useLicenseConfirmation } from './License';

/** A form that starts a license-gated operation, like the Hub download dialog does. */
function Gated({ run }: { run: (accept: boolean) => Promise<string> }) {
  const lic = useLicenseConfirmation();
  const [result, setResult] = useState('idle');
  return (
    <>
      <Button
        onClick={() =>
          void withLicenseConfirmation(run, lic.confirm).then((r) => setResult(r ?? 'declined'))
        }
      >
        Start
      </Button>
      <output>{result}</output>
      {lic.dialog}
    </>
  );
}

const need = () =>
  new NanoApiError('license_confirmation_required', 'confirm', {
    status: 409,
    license: licenseRequiresConfirmation,
  });

describe('license confirmation dialog', () => {
  it('shows the verdict, requires the checkbox, then repeats with accept_license', async () => {
    const run = vi.fn((accept: boolean) =>
      accept ? Promise.resolve('started') : Promise.reject(need()),
    );
    render(<Gated run={run} />);
    fireEvent.click(screen.getByRole('button', { name: 'Start' }));
    const dialog = await screen.findByRole('dialog');
    expect(dialog).toHaveTextContent('Подтвердите условия лицензии');
    expect(dialog).toHaveTextContent('Llama 3.2 Community License');
    expect(dialog).toHaveTextContent('license.agreement');
    expect(dialog).toHaveTextContent('Указывать авторство: «Built with Llama»');
    const ok = screen.getByRole('button', { name: 'Принять и продолжить' });
    expect(ok).toBeDisabled();
    fireEvent.click(screen.getByRole('checkbox'));
    expect(ok).toBeEnabled();
    fireEvent.click(ok);
    await waitFor(() => expect(screen.getByRole('status')).toHaveTextContent('started'));
    expect(run.mock.calls.map((c) => c[0])).toEqual([false, true]);
  });

  it('cancel: nothing is started', async () => {
    const run = vi.fn(() => Promise.reject(need()));
    render(<Gated run={run} />);
    fireEvent.click(screen.getByRole('button', { name: 'Start' }));
    await screen.findByRole('dialog');
    fireEvent.click(screen.getByRole('button', { name: 'Отменить' }));
    await waitFor(() => expect(screen.getByRole('status')).toHaveTextContent('declined'));
    expect(run).toHaveBeenCalledTimes(1);
  });

  it('is translated', async () => {
    setLocale('en');
    render(<Gated run={() => Promise.reject(need())} />);
    fireEvent.click(screen.getByRole('button', { name: 'Start' }));
    const dialog = await screen.findByRole('dialog');
    expect(dialog).toHaveTextContent('Confirm the license terms');
    expect(dialog).toHaveTextContent('Attribute: “Built with Llama”');
    expect(dialog.textContent).not.toMatch(/[А-Яа-яЁё]/);
  });
});
