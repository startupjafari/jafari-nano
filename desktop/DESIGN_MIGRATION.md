# Перевод Desktop на дизайн-систему StudentHub — завершён

Запись о завершённой работе. Действующие правила — `DESIGN_RULES.md`; этот файл больше не
чеклист и новых пунктов не получает.

## Что сделано

- **Фундамент**: токены и `index.css` из StudentHub, кит `shared/ui`, AppShell.
- **Экраны** (PR #12, #14, #15, #16): Dashboard, Playground (+ `MessageMeta`), Models
  (+ `ModelDetailDialog`), Runtimes, Hardware, Benchmark, Knowledge, Memory, Router, API,
  Settings, подключение к демону (`ConnectionPanel`, офлайн-ветка `App.tsx`). Сетка 12 колонок
  заменена паттернами §9, старые обёртки — компонентами кита, ручные формы и диалоги —
  `Label`/`FieldError`/`Modal`/`useConfirm`.
- **Финальная уборка** (`chore/desktop-design-cleanup`):
  - удалены временный слой `src/styles/legacy.css` и его импорт, расширение twMerge для
    старых ролей (`shared/lib/utils.ts`) с его тестом, `PageGrid`/`SPAN` из
    `components/Page.tsx`, `components/data.tsx` (`Stat`/`KeyValues`/`Table`/`Bars`), неиспользуемый
    `OfflineHint` из `components/states.tsx`;
  - храповые списки `LEGACY_FILES`/`RAW_CONTROL_FILES` в `src/architecture.test.ts` заменены
    жёсткими запретами (DESIGN_RULES §13);
  - `MetricTile`: длинное строковое значение не переносится — многоточие и полный текст в
    `title` (D14), тест в `kit.test.tsx`;
  - произвольных брейкпойнтов и container queries от старой сетки не осталось
    (`@container` есть только в `card.tsx` кита, как в StudentHub).

## Оставлено сознательно

- **Обзор — три плитки в ряд до `2xl`**, а не четыре с `xl` (§9.8). Половина значений —
  строки (id модели, адрес API). После правки `MetricTile` они не переносятся, но на 1280 px
  при четырёх в ряд обрезаются до «qwen3.5-…» и «127.0.0.1:…»; при трёх — видны целиком.
- **История бенчмарков на 1024 px с развёрнутым сайдбаром** обрезает заголовки узких колонок
  («Набор», «Метрик»; на 1280 — «Метрик»). Это не вопрос ширин: таблице достаётся ~680 px, а
  одни заголовки восьми колонок занимают ~660 px плюс дата ~150 px — любая раскладка `cols`
  режет что-то другое («Сценарий», дату). Решение структурное (скрыть «Набор»/«Метрик» до `xl`
  или перенести дату под название сценария); до него — свернуть сайдбар (D1).
- `LoadingBlock` в `components/states.tsx` остаётся: запасной скелетон `QueryView` и
  загрузка в `ModelDetailDialog` и в панели «Готовность» Обзора.
- `RAW_CONTROL_HOMES` — постоянное исключение для строк навигации `AppShell` (§12 п. 2).
