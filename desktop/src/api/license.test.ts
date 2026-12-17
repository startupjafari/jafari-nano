import { describe, expect, it, vi } from 'vitest';

import { licenseForbidden, licenseRequiresConfirmation } from '../test/platform-fixtures';
import { NanoApiError } from './errors';
import {
  verdictConditions,
  verdictReasons,
  verdictSeverity,
  withLicenseConfirmation,
} from './license';

const needConfirm = () =>
  new NanoApiError('license_confirmation_required', 'confirm', {
    status: 409,
    license: licenseRequiresConfirmation,
  });

describe('license confirmation flow (409 → show verdict → repeat with accept_license)', () => {
  it('no license question: runs once without accepting anything', async () => {
    const run = vi.fn((accept: boolean) => Promise.resolve(`ok:${accept}`));
    const confirm = vi.fn();
    expect(await withLicenseConfirmation(run, confirm)).toBe('ok:false');
    expect(run).toHaveBeenCalledTimes(1);
    expect(confirm).not.toHaveBeenCalled();
  });

  it('409: shows the verdict, and only after "yes" repeats with accept_license = true', async () => {
    const run = vi.fn((accept: boolean) =>
      accept ? Promise.resolve('started') : Promise.reject(needConfirm()),
    );
    const confirm = vi.fn(() => Promise.resolve(true));
    expect(await withLicenseConfirmation(run, confirm)).toBe('started');
    expect(run.mock.calls.map((c) => c[0])).toEqual([false, true]);
    expect(confirm).toHaveBeenCalledWith(licenseRequiresConfirmation, expect.any(NanoApiError));
  });

  it('409 and "no": nothing is started, null is returned', async () => {
    const run = vi.fn(() => Promise.reject(needConfirm()));
    expect(await withLicenseConfirmation(run, () => Promise.resolve(false))).toBeNull();
    expect(run).toHaveBeenCalledTimes(1);
  });

  it('a second 409 (merge → create_derivative) is asked again, never accepted silently', async () => {
    let n = 0;
    const run = vi.fn(() => (n++ < 2 ? Promise.reject(needConfirm()) : Promise.resolve('merged')));
    const confirm = vi.fn(() => Promise.resolve(true));
    expect(await withLicenseConfirmation(run, confirm)).toBe('merged');
    expect(confirm).toHaveBeenCalledTimes(2);
  });

  it('a forbidden license (403) and other errors are thrown, not confirmed', async () => {
    const forbidden = new NanoApiError('permission_denied', 'forbidden', {
      status: 403,
      license: licenseForbidden,
    });
    const confirm = vi.fn();
    await expect(withLicenseConfirmation(() => Promise.reject(forbidden), confirm)).rejects.toBe(
      forbidden,
    );
    await expect(
      withLicenseConfirmation(() => Promise.reject(new NanoApiError('network', 'down')), confirm),
    ).rejects.toBeInstanceOf(NanoApiError);
    expect(confirm).not.toHaveBeenCalled();
  });

  it('a 409 without a verdict body is not a confirmation (nothing to show)', async () => {
    const bare = new NanoApiError('license_confirmation_required', 'x', { status: 409 });
    await expect(withLicenseConfirmation(() => Promise.reject(bare), vi.fn())).rejects.toBe(bare);
  });
});

describe('verdict helpers', () => {
  it('orders verdicts and exposes reasons and conditions', () => {
    expect(verdictSeverity({ verdict: 'allowed' })).toBe(0);
    expect(verdictSeverity(licenseRequiresConfirmation.verdict)).toBe(2);
    expect(verdictSeverity(licenseForbidden.verdict)).toBe(3);
    expect(verdictConditions(licenseRequiresConfirmation.verdict)).toHaveLength(2);
    expect(verdictReasons(licenseForbidden.verdict)[0]?.code).toBe(
      'combination.share_alike_conflict',
    );
    expect(verdictConditions(licenseForbidden.verdict)).toEqual([]);
  });
});
