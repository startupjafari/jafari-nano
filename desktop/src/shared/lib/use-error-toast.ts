import { useCallback, useEffect } from 'react';
import { toast } from 'sonner';

/**
 * Серверная или техническая ошибка — тостом в правый нижний угол, а не плашкой в потоке
 * (StudentHub DESIGN_SYSTEM §9, §10.3; Desktop DESIGN_RULES.md §8). Отказ демона, сбой сети,
 * неудачная задача — всё, что не про конкретное поле, всплывает тостом.
 *
 * Почему не плашка над формой: она раздвигает вёрстку ровно в момент повторной попытки —
 * поля и кнопки уезжают из-под курсора. Ошибки отдельных полей тост не заменяет: их место
 * в строке подписи поля (`FieldError`).
 *
 * `id` — свой у каждой формы: повторный отказ обновляет тот же тост, а не копит стопку.
 *
 * Отличие от StudentHub: там `show(error)` переводит `code` словарём `Errors`. В Desktop
 * текст ошибки знает слой API (`describeError` в src/api/errors.ts), а `shared` о домене не
 * знает — поэтому текст передаёт вызывающий (`describe`), а обёртка с готовым `describe`
 * живёт в src/components/errors.ts (`useApiErrorToast`).
 */
export function useErrorToast(
  id: string,
  describe: (error: unknown) => string = (e) => (e instanceof Error ? e.message : String(e)),
): {
  show: (error: unknown) => void;
  showText: (text: string) => void;
} {
  const show = useCallback(
    (e: unknown) => {
      toast.error(describe(e), { id });
    },
    [id, describe],
  );

  const showText = useCallback(
    (text: string) => {
      toast.error(text, { id });
    },
    [id],
  );

  // Тост живёт ровно столько, сколько форма: окно закрыли — сообщение о его ошибке уносим
  // следом. Гасить тост ПЕРЕД новой попыткой нельзя: sonner размонтирует закрытый тост через
  // 200 мс, и ответ, пришедший в это окно, обновил бы уже помеченную запись.
  useEffect(
    () => () => {
      toast.dismiss(id);
    },
    [id],
  );

  return { show, showText };
}
