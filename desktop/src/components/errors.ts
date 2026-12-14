import { describeError } from '../api/errors';
import { useErrorToast } from '../shared/lib/use-error-toast';

/**
 * Тост ошибки API (DESIGN_RULES.md §8): `useErrorToast` кита с текстом из слоя API —
 * `describeError` знает коды демона и сетевые сбои. Одна форма/действие — один `id`:
 * повторный отказ обновляет тот же тост.
 *
 *   const { show } = useApiErrorToast('models-import');
 *   try { await client.importModel(…) } catch (e) { show(e) }
 */
export function useApiErrorToast(id: string) {
  return useErrorToast(id, describeError);
}
