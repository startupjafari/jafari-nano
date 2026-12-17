import { NanoApiError } from './errors';
import type { Combined, LicenseCondition, Verdict } from './platform';

/**
 * The license gate of the daemon (`ops::license_gate`, TD-049): a download, a conversion or a
 * merge answers `409 license_confirmation_required` with the verdict when the license needs
 * the user's agreement, and `403 permission_denied` with the verdict when it forbids the
 * operation. The client shows the verdict and, only after an explicit "I agree", repeats the
 * SAME request with `accept_license: true` (the daemon then records the acceptance).
 *
 *   const result = await withLicenseConfirmation(
 *     (accept) => client.enqueueDownload({ ...body, accept_license: accept }),
 *     (license) => askUser(license),          // resolves true / false
 *   );
 *   // result === null → the user declined; nothing was started
 *
 * A merge is checked twice (`merge`, then `create_derivative`): a second 409 for the other
 * operation is shown again, at most `maxRounds` times, never accepted silently.
 */
export async function withLicenseConfirmation<T>(
  run: (acceptLicense: boolean) => Promise<T>,
  confirm: (license: Combined, error: NanoApiError) => Promise<boolean>,
  maxRounds = 3,
): Promise<T | null> {
  let accept = false;
  for (let round = 0; ; round++) {
    try {
      return await run(accept);
    } catch (e) {
      if (!(e instanceof NanoApiError) || !e.needsLicenseConfirmation || round >= maxRounds) {
        throw e;
      }
      const ok = await confirm(e.license!, e);
      if (!ok) return null;
      accept = true;
    }
  }
}

/** Severity of a verdict, least → most restrictive (nano-license `Verdict` order). */
export function verdictSeverity(v: Verdict): 0 | 1 | 2 | 3 {
  switch (v.verdict) {
    case 'allowed':
      return 0;
    case 'allowed_with_conditions':
      return 1;
    case 'requires_confirmation':
      return 2;
    case 'forbidden':
      return 3;
  }
}

export function verdictConditions(v: Verdict): LicenseCondition[] {
  return 'conditions' in v ? v.conditions : [];
}

export function verdictReasons(v: Verdict): { code: string; message: string }[] {
  return 'reasons' in v ? v.reasons : [];
}
