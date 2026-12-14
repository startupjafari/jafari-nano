import { useEffect } from 'react';

import { useApiErrorToast } from './errors';

/**
 * A job that could not be started (`useJobRunner().error`) is an action error, not a load
 * error: it goes to a toast (DESIGN_RULES.md §8), not into the flow next to the form.
 * One `id` per action; a repeated failure updates the same toast.
 *
 *   const runner = useJobRunner(…);
 *   useJobErrorToast('models-job', runner.error);
 */
export function useJobErrorToast(id: string, error: unknown) {
  const { show } = useApiErrorToast(id);
  useEffect(() => {
    if (error) show(error);
  }, [error, show]);
}
