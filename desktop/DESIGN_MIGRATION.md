# Перевод экранов Desktop на дизайн-систему StudentHub

Рабочий чеклист для агентов, которые переводят экраны. Правила — в `DESIGN_RULES.md`.
Первоисточник — `studenthub/docs/DESIGN_SYSTEM.md` и `FRONTEND_RULES.md`, их только читаем.
Здесь записано, **что именно поменять в каждом файле** и как не сломать то, что уже
проверяется.

Состояние на старте:

- Фундамент переведён полностью: токены и `index.css` взяты из StudentHub, кит `shared/ui`
  портирован, AppShell переведён.
- `components/Page.tsx`, `data.tsx` и `states.tsx` стали тонкими обёртками над китом.
  Поэтому старые экраны **уже выглядят** почти как StudentHub: контролы 36–40 px, кольцо
  фокуса, карточки `ring-1`.
- Устройство самих экранов осталось старым:
  - сетка 12 колонок `PageGrid`/`SPAN`;
  - типографские роли `text-caption` / `text-body` / …;
  - обёртки `Stat` / `KeyValues` / `Table` / `Bars`;
  - ручные формы и диалоги.

  Эту часть и переводим.

---

## 0. Как пользоваться

1. Возьмите свой экран из §4. Сначала прочитайте файл целиком. Номера строк указаны на
   момент написания и могут уехать — ориентируйтесь по коду, а не по номеру.
2. Пройдите чеклист экрана. Затем пройдите общий чеклист готовности (§0.4).
3. **Экран считается переведённым**, когда:
   - его файлы ушли из ратчетов в `src/architecture.test.ts`:
     - `LEGACY_FILES` — старые имена из `styles/legacy.css`, `PageGrid`/`SPAN`, импорт
       `components/data`;
     - `RAW_CONTROL_FILES` — ручные `<button|input|textarea|select|table|h1|dialog>`;
   - тест «old Jafari Terminal grid» прошёл. Он падает **в обе стороны**: на новом нарушителе
     и на файле, который остался в списке, хотя уже чист. Перевели файл — удалите его строку
     из списка в том же коммите.
4. Одна ветка/PR на агента, коммиты по экрану. Коммиты:
   - пишутся на английском в стиле conventional, scope `desktop`, например
     `refactor(desktop): migrate Runtimes screen to StudentHub patterns`;
   - не содержат упоминаний агента.

### 0.1 Регулярные выражения ратчетов (что ищет тест)

```
LEGACY:      text-(title|heading|body|label|caption|mono|display)
             --(h|s|r|control)-*   --gap  --header-height  --row-height  --radius-surface …
             PageGrid  SPAN  components/data'
RAW_CONTROL: <button  <input  <textarea  <select  <table  <h1  <dialog
```

Комментарии из исходника вырезаются до проверки. `text-mono` — тоже старая роль: в
StudentHub её нет.

### 0.2 Проверки (из `desktop/`)

```bash
export PATH=$HOME/.nvm/versions/node/v24.21.0/bin:$PATH
pnpm lint && pnpm typecheck && pnpm test && pnpm format:check && pnpm build
pnpm e2e        # mock-тесты идут всегда; real-* пропускаются без бинарника jafari-nano
```

- `pnpm e2e` перезаписывает **все** снимки в `e2e/screenshots/` (они под git). В коммит
  добавляйте только снимки своих экранов (`git add e2e/screenshots/<свои>.png`), остальные
  откатите.
- Снимки `real-*` без бинарника не обновятся — так и укажите в PR.
- Снимки «до/после» для себя кладите в scratchpad своей сессии, **не в репозиторий**.

### 0.3 Инварианты, которые нельзя сломать

**Фаза 12** (охраняет `architecture.test.ts`, первый блок):

- UI ходит в движок только через HTTP-клиент `src/api`;
- внешних сетевых origin нет;
- тестовых данных в прод-коде нет;
- чего нет в API, показывается **честным пустым состоянием** (`Unavailable`: причина, нужные
  эндпоинты, команда CLI), а не придуманными числами. Нет значения — `null`, и плитка
  покажет «—».

**Селекторы тестов.** Это контракт, менять нельзя. Нужно ещё и при смене компонента:
если `Stat` заменили на `MetricTile`, `role=group` с тем же именем должен остаться.

| Где        | Селектор                                                                                                                                                                                                                                                                                                                                                                                                                                                       | Кто проверяет                          |
| ---------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------- |
| везде      | `role=status` с именем «Загрузка» на **любой** заглушке загрузки (по нему e2e `settled()` ждёт конца загрузки; без него снимок поймает скелетон)                                                                                                                                                                                                                                                                                                               | e2e helpers, screens.test              |
| везде      | после загрузки на экране mock-демона нет ни одного `role=alert` (тест «every section renders without errors»)                                                                                                                                                                                                                                                                                                                                                  | e2e mock                               |
| ошибка API | `role=alert` содержит текст, «код: internal» и кнопку «Повторить» (`ErrorState` из `components/states`)                                                                                                                                                                                                                                                                                                                                                        | screens.test (Models)                  |
| AppShell   | `[data-phase=connected]`, `[data-phase=offline]`, кнопки навигации с именами разделов, `.sh-page-fill`                                                                                                                                                                                                                                                                                                                                                         | e2e                                    |
| страница   | `[data-page=<section>]` (ставит `Page`)                                                                                                                                                                                                                                                                                                                                                                                                                        | e2e                                    |
| плитки     | `role=group` + `aria-label` = подпись плитки, `[data-stat]` (offline: `[data-stat]` должно быть 0)                                                                                                                                                                                                                                                                                                                                                             | screens.test, e2e                      |
| Dashboard  | группы «Движок» (текст «Nano Router»), «Загруженная модель», «Токенов в секунду» (содержит «—», «GET /api/v1/stats», с mock — «21,4»), «CPU демона» («—»)                                                                                                                                                                                                                                                                                                      | screens.test, e2e                      |
| Router     | группа «Решений» («12»), текст «Маршрутизатор недоступен», `/pinned-model/`, текст запроса «Сколько будет 17 * 23?» в истории; на real — `[data-unavailable]` = 0                                                                                                                                                                                                                                                                                              | screens.test, e2e                      |
| Models     | «Моделей нет»; кнопка «Импорт GGUF» **внутри `<header>`** (шапка `PageHeader`); `role=dialog` с полями по label «Путь к .gguf», «Идентификатор» и кнопкой «Импортировать»; кнопка «Подробнее о qwen3.5-2b-q4» → `role=dialog` с текстом «совместима»; строка `Qwen3.5 2B Q4_K_M`                                                                                                                                                                               | screens.test, e2e                      |
| Knowledge  | «Документов нет»; `[data-unavailable]` с `DELETE /api/v1/knowledge/documents/{id}`; кнопка «Текст» (exact); поля `#k-col`, `#k-src`, `#k-text`; «Индексировать»; кнопка «BM25» (exact); textbox «Запрос»; «Найти»; текст `/результатов · режим bm25/`                                                                                                                                                                                                          | screens.test, e2e real                 |
| Benchmark  | первые два `role=checkbox` на экране — галочки истории (не ставьте чекбоксы выше таблицы); после сравнения виден текст `tokenizer.throughput`                                                                                                                                                                                                                                                                                                                  | e2e                                    |
| Playground | textbox «Сообщение»; кнопки «Отправить», «Стоп», «Deep», «Продолжить»; switch «Память сессии»; combobox «Длина ответа» (текст «Авто»/«2048»); `[data-role=user\|assistant]`, `[data-status]`, `[data-finish]`, `[data-truncated]` с «Ответ обрезан по лимиту длины» и «512 токенов»; ошибка — `role=alert` с «Ответ не получен: …» и «код: …»; «Генерация остановлена до начала ответа.»; «Почему этот маршрут»; `[data-unavailable]` с `/v1/chat/completions` | PlaygroundView.test, screens.test, e2e |
| offline    | текст «Нет связи с демоном», `Демон не отвечает по адресу …`                                                                                                                                                                                                                                                                                                                                                                                                   | screens.test, e2e                      |

### 0.4 Общий чеклист готовности экрана

```
[ ] Каркас — <Page id> (PageHeader из реестра разделов); своего заголовка/<h1> нет
[ ] PageGrid/SPAN убраны: секции раскладывает flex/grid из §2
[ ] Ни одного старого имени: text-caption/body/label/heading/mono, --h-*, --gap, …
[ ] components/data не импортируется: MetricTile, KeyValueList, Meter/BarList, Table кита
[ ] Цвета — только семантические токены; отступы — 1/1.5/2/3/4/6
[ ] Async-область в порядке «скелетон → ошибка+Повторить → пусто+следующий шаг → данные»
[ ] Ошибка действия (не загрузки) — тост useApiErrorToast(id), а не toast.error/плашка
[ ] Деструктивное действие — useConfirm({ destructive: true }) или AlertDialog
[ ] Кнопка не disabled без объяснения: ошибка ввода — FieldError + aria-invalid
[ ] Иконочные кнопки с aria-label; фокус виден везде
[ ] Длинные значения — TableText/Tooltip, а не обрезка без подсказки
[ ] Технические значения (пути, id, эндпоинты) — font-mono text-xs + data-selectable (D8)
[ ] Проверено в светлой и тёмной теме, на 900 px (minWidth окна) и 1280 px
[ ] Файл удалён из LEGACY_FILES / RAW_CONTROL_FILES; все проверки §0.2 зелёные
```

---

## 1. Предусловия от фундамента

Пробелы кита, найденные при аудите экранов. П1–П3 закрыты в фундаменте (DESIGN_RULES D14);
экранные агенты кит без нужды не правят (§5).

| #   | Пробел                                                                                                | Статус                                                                                                                                                                                                                                                                                                            |
| --- | ----------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| П1  | `MetricTile` не нёс `role="group"`, `aria-label`, `data-stat` (контракт тестов давала обёртка `Stat`) | **Закрыто**: плитка сама — группа с `aria-label={label}` и `data-stat={label}`; обёртка `Stat` их больше не добавляет. Экран оборачивать плитку не должен                                                                                                                                                         |
| П2  | `hint` в `MetricTile` обрезается без полного текста                                                   | **Закрыто**: строковый `hint` дублируется в `title`. Экранам всё равно держать `hint` коротким (§2.2)                                                                                                                                                                                                             |
| П3  | `Alert` всегда `role="alert"`                                                                         | **Закрыто**: `role="alert"` только у `variant="destructive"`, у остальных `role="note"`. Передавать `role` вручную не нужно                                                                                                                                                                                       |
| П4  | Нет блока кода (`<pre>` журнала, сниппета конфига) — в ConnectionPanel и API классы расходятся        | **Закрыто**: `CodeBlock` в `shared/ui/code-block.tsx` (`rounded-lg bg-muted p-3 font-mono text-xs`, `data-selectable`, `sh-scroll`; высоту задаёт экран классом `max-h-*`), тест в `kit.test.tsx`, строка в DESIGN_RULES §6.1. Блок кода в ConnectionPanel (A) и API (C) — только через него, без ручных классов. |

`ConfirmProvider` **уже смонтирован** в `src/app/App.tsx`, поэтому `useConfirm()` доступен
на всех экранах. Unit-тесты рендерят экран напрямую: `render(<SettingsView />)` в
`screens.test.tsx` и `PlaygroundView.test.tsx`. Экран, который начал звать `useConfirm`,
нужно оборачивать в тесте в `<ConfirmProvider>`. Иначе `useConfirm` бросит
«must be used within <ConfirmProvider>».

---

## 2. Замены: старое → StudentHub

### 2.1 Типографика и токены

| Было                                         | Стало                                                                                            |
| -------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| `text-title`                                 | заголовок страницы — только `PageHeader` (через `Page`); заголовок окна — проп `title` у `Modal` |
| `text-heading`                               | шапка панели — `SectionPanel title`; подзаголовок внутри панели/окна — `text-sm font-semibold`   |
| `text-body`                                  | `text-sm` (у `Card` он уже стоит — чаще класс просто убрать)                                     |
| `text-label`                                 | `Label` кита у поля; подпись без поля — `text-sm font-medium`                                    |
| `text-caption`                               | `text-xs text-muted-foreground` (мета, пояснения)                                                |
| `font-mono text-mono`                        | `font-mono text-xs` + `data-selectable` (D8: только технические значения)                        |
| `text-display`                               | `MetricTile` или `text-2xl font-semibold`                                                        |
| `h-(--h-md)` и прочие `--h-*`, `--control-*` | проп `size` у контрола (`sm 32 · md 36 · lg 40 · xl 44`), классов высоты нет                     |
| `gap-(--gap)`                                | `gap-4`                                                                                          |
| `min-h-(--header-height)`                    | убрать: высоту шапки держит `PageHeader`                                                         |
| `rounded-md` у вложенного блока              | `rounded-lg`; контрол/поверхность — `rounded-xl` (их дают компоненты)                            |
| `border border-border` у карточки-блока      | `Card` (`ring-1 ring-foreground/10`) или `Card size="sm"`                                        |
| `<b>` в тексте                               | `<span className="font-semibold">`                                                               |

### 2.2 Компоненты

| Было (legacy)                                                       | Стало                                                                                                                                                                                                                                                                                                                                                  |
| ------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `<PageGrid>` + `SPAN.*`                                             | раскладка §2.3                                                                                                                                                                                                                                                                                                                                         |
| `Stat`                                                              | `MetricTile` из `shared/ui/metric-tile`: `icon` — **компонент** lucide (`Cpu`), не элемент; `label`; `value` — **уже отформатированная строка** (`num(x)`, `bytes(x)`) или `null`; `hint`; `valueTone` (`text-success` / `text-warning` / `text-destructive`); `onSelect` — переход в раздел через `useUi((s) => s.go)`                                |
| `Stat tone="ok\|warn\|bad"`                                         | `valueTone="text-success\|text-warning\|text-destructive"`                                                                                                                                                                                                                                                                                             |
| `Stat` без `icon`                                                   | у каждой плитки своя осмысленная иконка (`Stat` подставлял `Activity`)                                                                                                                                                                                                                                                                                 |
| `KeyValues items`                                                   | `KeyValueList items` (тот же формат `[label, value][]`; пустое значение само станет «пусто»)                                                                                                                                                                                                                                                           |
| `Meter value label`                                                 | `Meter ratio label valueText?` из `shared/ui/chart` (`ratio` 0..1; при `null` не рендерить)                                                                                                                                                                                                                                                            |
| `Bars data label`                                                   | `BarList items={Object.entries(data).map(([key, value]) => ({ key, label: fmt(key), value }))}` из `shared/ui/chart`                                                                                                                                                                                                                                   |
| `Table head rows empty`                                             | `Table` кита: `Table fixed cols={[…]}` + `TableHeader/TableRow/TableHead/TableBody/TableCell`; числовая колонка — `TableHead numeric` + `tabular-nums`; длинное значение — `TableText`; нет значения — `TableText value={null}` / `<TableEmpty />` («пусто»); пустая таблица — `EmptyState` вместо таблицы; загрузка — `TableSkeletonRows columns={N}` |
| `LoadingBlock` на месте плиток/таблицы                              | скелетон формы контента: `MetricTile loading` в той же сетке, `TableSkeletonRows`. Обёртка обязана нести `role="status" aria-label="Загрузка"` — проще всего через `QueryView skeleton={…}`                                                                                                                                                            |
| `<p className="text-body text-muted-foreground">Ничего нет.</p>`    | `EmptyState icon title description action?`: что пусто, почему и что сделать дальше                                                                                                                                                                                                                                                                    |
| `Dialog` + `DialogContent`                                          | `Modal({ onClose, title, onBack?, headerAction?, size: 'md'\|'lg'\|'xl'\|'2xl'\|'3xl', height: 'auto'\|'stable'\|'tall', bodyClassName, children })`. Ряд кнопок внизу тела: `flex items-center justify-between gap-2` (уход слева, подтверждение справа)                                                                                              |
| своё окно «вы уверены?» / удаление без подтверждения                | `const confirm = useConfirm(); if (await confirm({ title, description, confirmLabel: 'Удалить', destructive: true })) …`. Если нужен контрол внутри (чекбокс «и файл весов»), остаётся `AlertDialog` кита                                                                                                                                              |
| `toast.error(describeError(e))`                                     | `const { show } = useApiErrorToast('<экран>-<действие>'); … catch (e) { show(e) }` (`components/errors.ts`)                                                                                                                                                                                                                                            |
| `toast.error('Выберите файл')` (валидация)                          | флаг `submitted` + объект `errors` + `FieldError` у поля + `aria-invalid` (DESIGN_RULES §9.3)                                                                                                                                                                                                                                                          |
| ручная плашка `rounded-lg border border-warning/40 bg-warning/10 …` | `Alert variant="warning\|info\|destructive"` + `AlertTitle`/`AlertDescription`; у не-ошибки роль `note` ставится сама (П3)                                                                                                                                                                                                                             |
| `title="…"` на бейдже/ячейке как подсказка                          | `Tooltip` кита (или `TableText` в таблице)                                                                                                                                                                                                                                                                                                             |
| `<label className="text-label">`                                    | `Label` кита (`htmlFor`)                                                                                                                                                                                                                                                                                                                               |
| поле формы `grid gap-1`                                             | `flex flex-col gap-2` (`Label` → контрол → `FieldError`)                                                                                                                                                                                                                                                                                               |
| форма `grid gap-3`                                                  | `flex flex-col gap-4`; ряд из двух полей — `grid grid-cols-2 gap-4`                                                                                                                                                                                                                                                                                    |
| `<pre className="… rounded-md bg-muted p-2 font-mono text-mono">`   | `rounded-lg bg-muted p-3 font-mono text-xs sh-scroll` + `data-selectable` (или кит, П4)                                                                                                                                                                                                                                                                |
| `<details><summary>`                                                | можно оставить нативным. `summary` — `cursor-default rounded-lg focus-visible:ring-4 focus-visible:ring-ring/20 outline-none`                                                                                                                                                                                                                          |
| `animate-pulse`                                                     | добавить `motion-reduce:animate-none`                                                                                                                                                                                                                                                                                                                  |

Что нельзя использовать в `hint` и в ячейке: длинные предложения. Плитка — одна строка
11 px. Объяснение переезжает в подзаголовок панели (`SectionPanel subtitle`), в `EmptyState`
или в `Tooltip`.

### 2.3 Раскладка страницы вместо `PageGrid`

`main` в AppShell уже даёт `p-4 md:p-6`, а `Page` — колонку `flex flex-col gap-4` с шапкой.
Внутри:

```tsx
<Page id="runtimes" actions={<Button size="md" variant="outline">…</Button>}>
  {/* ряд плиток (было SPAN.quarter ×4) */}
  <div className="grid grid-cols-2 gap-4 xl:grid-cols-4">
    <MetricTile … />
  </div>

  {/* панели парами (было SPAN.half) */}
  <div className="grid gap-4 lg:grid-cols-2">
    <SectionPanel title subtitle>…</SectionPanel>
    <SectionPanel title subtitle>…</SectionPanel>
  </div>

  {/* панель во всю ширину (было SPAN.full) — просто следующий ребёнок колонки */}
  <SectionPanel title subtitle bodyClassName="p-0">
    <Table fixed cols={[…]}>…</Table>
  </SectionPanel>
</Page>
```

- Окно не уже 900 px. На 1280 контент около 940 px, поэтому `grid-cols-2` для плиток
  годится всегда; при `xl` (окно ≥ 1280) их 4.
- Колонка из нескольких блоков в одной половине (было `${SPAN.half} flex flex-col gap-(--gap)`)
  — `<div className="flex flex-col gap-4">`.
- Таблица внутри `SectionPanel` — `bodyClassName="p-0"`, чтобы шапка таблицы `bg-muted`
  доходила до краёв карточки. Подпись под таблицей — `px-4 py-3 text-xs
text-muted-foreground`.
- Состояние ошибки или загрузки всей страницы — прямой ребёнок `Page`, без обёртки со `SPAN`.

---

## 3. AppShell и навигация — готово (фундамент)

`src/layout/AppShell.tsx` переведён на сайдбар StudentHub:

- фон `bg-muted/30`; сайдбар `w-72` / свёрнутый `w-17` (D1), `bg-sidebar border-r`;
- шапка `h-16` со знаком и именем `text-lg font-bold`;
- пункты `rounded-xl px-3 py-2.5 text-sm font-medium`, активный `bg-primary/10 text-primary`,
  подсказки в свёрнутом виде;
- внизу полоса связи с демоном: `data-phase`, aria-label «Демон: …», ведёт в раздел API;
- `main` — `sh-scroll sh-page-fill … p-4 md:p-6`.

Ручные строки навигации — постоянное исключение `RAW_CONTROL_HOMES` (DESIGN_RULES §6). Задач
по AppShell у экранных агентов нет. Подписи разделов в `app/sections.ts` не менять: по ним
e2e ищет кнопки навигации, а `Page` берёт заголовок и подзаголовок.

---

## 4. Чеклисты по экранам

Обозначения: **L** — в `LEGACY_FILES`, **R** — в `RAW_CONTROL_FILES`. Вес — оценка объёма
работы.

### 4.1 Dashboard — `features/dashboard/DashboardView.tsx` (L) · вес: средний

- [ ] Импорты, стр. 21–23: убрать `PageGrid`, `SPAN`, `components/data`. Взять
      `MetricTile`, `KeyValueList`, `EmptyState`.
- [ ] Ошибка страницы, стр. 82–90: `<Page id="dashboard"><ErrorState error onRetry /></Page>`,
      без `PageGrid`.
- [ ] Загрузка, стр. 95–99: вместо `LoadingBlock lines={6}` поставить сетку из 12
      `MetricTile loading` и два скелетона панелей. Обёртка — `role="status"
aria-label="Загрузка"`.
- [ ] 12 плиток, стр. 101–261:
  - сетка `grid grid-cols-2 gap-4 xl:grid-cols-4`, порядок сохранить;
  - `icon={<Gauge />}` → `icon={Gauge}`; `tone` → `valueTone`; `value` уже строки или
    `null` — так и оставить, **не передавать числа** (иначе пойдёт count-up, а текст в
    тестах станет промежуточным);
  - имена групп из §0.3 не менять;
  - сократить `hint` до одной строки (П2). Длинные ветки («нужно два замера с интервалом
    5 с», «API не отдаёт статистику движка (нужен GET /api/v1/stats)») укоротить так,
    чтобы `GET /api/v1/stats` остался в тексте группы «Токенов в секунду» — его проверяет
    тест.
- [ ] Переходы `onSelect`:
  - «Загруженная модель» → `models`;
  - «Рантайм» → `runtimes`;
  - «API» → `api`;
  - «GPU / VRAM» и «Память хоста» → `hardware`;
  - «Средняя задержка» и «Токенов в секунду» → `router` (если `routing`);
  - «Очередь» и «CPU демона» — без перехода.
- [ ] Панели «Готовность» и «Последние задачи», стр. 263–316: `grid gap-4 lg:grid-cols-2`.
  - `KeyValues` → `KeyValueList`.
  - Заметки, стр. 287: `text-caption` → `text-xs text-muted-foreground`.
  - Стр. 308: «Задач не было с запуска демона.» → `EmptyState` (icon `ListOrdered`,
    description — какие задачи здесь появятся).
  - Список `JobCard` уже row-card, `flex flex-col gap-2` — оставить.
- [ ] `engineLabel`/`cpuCores` экспортируются и покрыты тестами. Не трогать.

### 4.2 Playground — `PlaygroundView.tsx` (L, R) + `MessageMeta.tsx` (L) · вес: **самый большой**

Экран-рабочее место во всю высоту: история слева, диалог справа.

- [ ] Каркас, стр. 177–191 и 192: вместо своего `<div data-page>` + `PageHeader
bleed={false} className="min-h-(--header-height)"` поставить `<Page id="playground" fill
actions={…«Новый диалог» size="md"…}>`.
  - Под шапкой — одна `Card className="flex min-h-0 flex-1 flex-row gap-0 py-0"`, внутри
    `aside` и `section`.
  - Убрать `sectionById`: заголовок берёт `Page`.
  - `data-page` ставит `Page`.
- [ ] История, стр. 193–231:
  - `min-[1000px]:flex` → `lg:flex`;
  - ручной `<button>`, стр. 206–217 → `Button variant="ghost" size="md" className="w-full
min-w-0 justify-start"` с `aria-current`, активный — `bg-primary/10 text-primary` (как
    пункт навигации AppShell). Так уходит `h-(--h-md)` и файл выходит из **R**;
  - стр. 197 и 202: `text-caption` → `text-xs text-muted-foreground`. Пустая история — либо
    короткий `EmptyState` без иконки, либо оставить строку;
  - удаление диалога, стр. 218–227 — через `useConfirm({ title: 'Удалить диалог?',
destructive: true, confirmLabel: 'Удалить' })`. Тесты обернуть в `ConfirmProvider` (§1).
- [ ] Панель параметров, стр. 234–304:
  - `<label className="text-label">` → `Label`;
  - SelectTrigger `size="md"` оставить;
  - строку «Память сессии», стр. 300–303 → `ToggleSwitch id="pg-memory"` + `<Label
htmlFor="pg-memory">`. Имя switch «Память сессии» должно сохраниться;
  - `title` у триггера «Длина ответа», стр. 284 → `Tooltip`;
  - combobox «Длина ответа» и значения «Авто» / «2048» не менять.
- [ ] Лента, стр. 320:
  - добавить `sh-scroll`;
  - стр. 322–331: плашка «Nano Router не подключён» → `Alert variant="info"`
    (роль `note` — по умолчанию, П3);
  - стр. 333–338: пустая лента → `EmptyState` (icon `MessageSquare`, текст тот же).
- [ ] `Bubble`, стр. 398–490:
  - атрибуты `data-role`, `data-status`, `data-finish` сохранить;
  - ответ ассистента: `border bg-card` → `rounded-xl bg-card ring-1 ring-foreground/10`, а
    состояния error/cancelled — через `ring-destructive/40` / `ring-dashed`-эквивалент
    (или оставить `border` — это токены);
  - `animate-pulse` + `motion-reduce:animate-none`.
- [ ] `Notice`, стр. 492–525 → `Alert`:
  - `warning`, обрезано (роль `note` по умолчанию), `data-truncated`, кнопка «Продолжить» в
    `AlertDescription`;
  - `default`, остановлено (роль `note` по умолчанию), `data-cancelled`;
  - `destructive`, ошибка: `role="alert"` остаётся, `data-error`;
  - тексты «Ответ обрезан по лимиту длины», «512 токенов», «Ответ не получен: …»,
    «код: …» не менять;
  - стр. 483: `font-mono text-mono` → `font-mono text-xs`.
- [ ] Форма ввода, стр. 354–391: `Textarea` + `Button size="lg"` в ряд. Перевод строки — по
      Shift+Enter, это поведение не менять. «Стоп» — `variant="destructive"`.
- [ ] `MessageMeta.tsx`:
  - `text-caption` ×6 → `text-xs text-muted-foreground`;
  - `text-label` ×2 → `text-xs font-semibold text-foreground`;
  - `text-mono` ×2 → `font-mono text-xs`;
  - `<b>` → `font-semibold`;
  - блок «Почему этот маршрут», стр. 64: `rounded-lg border border-border p-3` →
    `rounded-lg bg-muted/40 p-3`. У `summary` — фокус по §2.2;
  - `data-meta` и `data-route` сохранить.
- [ ] После правок удалить `PlaygroundView.tsx` из **R** и **L**, а `MessageMeta.tsx` —
      из **L**.

### 4.3 Models — `ModelsView.tsx` (L) + `ModelDetailDialog.tsx` (L) · вес: большой

- [ ] Импорты, стр. 8–9 и 27–34: убрать `PageGrid`, `SPAN`, `components/data`, `Dialog*`.
- [ ] Задача и ошибка задачи, стр. 103–108:
  - `JobCard` — над таблицей, прямым ребёнком `Page`;
  - `runner.error` (задачу не удалось запустить) → тост `useApiErrorToast('models-job')`
    вместо `ErrorState compact`: это ошибка действия, а не загрузки.
- [ ] Реестр, стр. 109–214:
  - `SectionPanel bodyClassName="p-0"`;
  - `Table fixed cols={['28%','12%','9%','12%','9%','14%','16%']}` (подобрать по виду);
  - модель — `TableText value={sp.id}` + `display_name` вторым рядом `text-xs
text-muted-foreground`;
  - «—» → `TableText value={null}` / `TableEmpty`;
  - «Размер» — `TableHead numeric`;
  - бейдж состояния: `title` → `Tooltip`;
  - действия — иконки с `aria-label` («Подробнее о …» не менять), «Загрузить»/«Выгрузить»
    `size="sm" variant="ghost"`;
  - `QueryView skeleton={<TableSkeletonRows columns={7} />}`, пустое «Моделей нет» не
    менять.
- [ ] `unload`, стр. 78–90: `toast.error` → `useApiErrorToast('model-unload')`.
- [ ] `AddModelDialog`, стр. 247–387 → `Modal size="lg" title="Импорт локальной
GGUF-модели"`:
  - `role=dialog` даёт Radix;
  - описание — первым абзацем `text-sm text-muted-foreground`, `code` → `font-mono text-xs`;
  - поля — `flex flex-col gap-2` с `Label`. Подписи «Путь к .gguf» и «Идентификатор» не
    менять: по ним e2e делает `getByLabel`;
  - `disabled={!valid}` → `submitted` + `FieldError` («Нужен путь к файлу .gguf») +
    `aria-invalid`;
  - кнопки: «Отмена» слева, «Импортировать» справа (`justify-between`), `size="lg"`;
  - кнопка открытия остаётся в `Page actions`: e2e ищет её внутри `<header>`.
- [ ] `RemoveModelDialog`, стр. 389–448:
  - остаётся `AlertDialog`, потому что внутри чекбокс;
  - `<label className="… text-body">` → `Checkbox id` + `Label htmlFor`;
  - подтверждение — деструктивного вида;
  - `toast.error` → `useApiErrorToast('model-remove')`.
- [ ] `ModelDetailDialog.tsx` → `Modal size="2xl" title={id}`:
  - описание первым абзацем;
  - `KeyValues` → `KeyValueList`, `Meter` → chart `Meter` (`ratio`, `valueText` вместо
    строки «нужно/доступно» над ним);
  - `text-heading` → `text-sm font-semibold`;
  - `compatibility_error` → `Alert variant="destructive"`;
  - `blockers` → `Alert variant="destructive"` со списком;
  - `warnings` → `Alert variant="warning"`;
  - «Отчёт не сформирован.» и «рекомендаций нет» → короткий `EmptyState` (в модалке — без
    `fill`);
  - Badge «совместима» и текст «совместима» не менять.

### 4.4 Runtimes — `features/runtimes/RuntimesView.tsx` (L) · вес: средний

- [ ] Плитки, стр. 47–80: сетка §2.3.
  - Иконки: `Server` (backend), `Layers` (экземпляры), `ListOrdered` (очередь), `RotateCcw`
    (перезапуски).
  - `value={st.loaded.length}` → `String(…)`.
  - `tone="warn"` → `valueTone="text-warning"`.
  - Длинный `hint` про счётчики супервизора укоротить: подробности уже есть в
    «Диагностике».
- [ ] «Сборки llama.cpp», стр. 84–139:
  - `runtime_dir`, стр. 103 — в `subtitle` панели моноширинным или первой строкой `px-4
py-3`;
  - таблица — кит, `fixed cols`;
  - `probe_error`, стр. 125–128 → `Badge variant="destructive"` + `Tooltip`/`TableText`
    с текстом ошибки;
  - «Устройства» — `numeric`;
  - пустое «Сборок нет» оставить;
  - скелетон — `TableSkeletonRows columns={6}`.
- [ ] «Загруженные экземпляры», стр. 141–170: таблица кита. Пусто («Ни одна модель не
      загружена.») → `EmptyState` вместо таблицы. RAM и PID — `numeric`.
- [ ] «Внешние серверы», стр. 172–200: пустой текст → `EmptyState` (почему пусто: задаются
      в `[inference]`, удалённые выключены по умолчанию). URL — `TableText` моноширинным.
- [ ] «Диагностика», стр. 202–233: `KeyValueList`.

### 4.5 Hardware — `features/hardware/HardwareView.tsx` (L) · вес: средний

- [ ] Плитки, стр. 47–74: иконки `MonitorCog` (класс), `Cpu` (ядра), `MemoryStick` (память),
      `HardDrive`/`Microchip` (GPU). `hint` укоротить; «по эффективным лимитам» → в `Tooltip`
      или убрать.
- [ ] Шесть панелей `SPAN.half`, стр. 76–273: две колонки `grid gap-4 lg:grid-cols-2`.
      Последняя колонка (стр. 249: `gap-(--gap)`) → `flex flex-col gap-4`.
- [ ] «Процессор»: флаги CPU — `Badge variant="outline"` в `flex flex-wrap gap-1`, оставить.
      Пустое — `text-xs text-muted-foreground`.
- [ ] «Память», стр. 129–144: строка «Занято … / из …» + `Meter` → chart `Meter
ratio={…} valueText={`${bytes(used)} из ${bytes(total)}`}` без отдельной строки.
- [ ] «GPU и VRAM», стр. 166–191:
  - `text-label` → `text-sm font-medium`;
  - мета → `text-xs text-muted-foreground`;
  - «GPU не обнаружен.» → `EmptyState` (что делать: инференс на CPU, см. «Рантаймы»).
- [ ] «Backends», стр. 199–220: пусто → `EmptyState` с переходом в «Рантаймы» (`Button
variant="outline" size="md" onClick={() => go('runtimes')}`).
- [ ] «Заметки обнаружения», стр. 255: `text-caption` → `text-xs`. Строки `text-warning`
      оставить. `Unavailable` про оптимизатор оставить как есть.

### 4.6 Benchmark — `features/benchmark/BenchmarkView.tsx` (L) · вес: средний

- [ ] «Запуск», стр. 62–138: форма по DESIGN_RULES §9.3 (`flex flex-col gap-4`, поля `flex flex-col
gap-2`).
  - «Раунды (1–100)» и «Итерации (1–100 000)» сейчас молча отбрасывают неверное
    (`intOrUndef`). Нужно: `submitted` + `FieldError` + `aria-invalid`.
  - Подсказку про CLI, стр. 132–135 → `text-xs text-muted-foreground`, `code` → `font-mono
text-xs`.
- [ ] «Текущий запуск», стр. 140–155:
  - `runner.error` в `<p text-destructive>` → тост `useApiErrorToast('bench-run')`;
  - «Запусков в этой сессии не было.» → `EmptyState`.
- [ ] «История», стр. 157–254:
  - таблица кита `fixed cols`, первая колонка — `Checkbox` (узкая). Это должны остаться
    **первые чекбоксы на экране** (e2e);
  - имя: `title={r.file}` → `TableText`;
  - «Метрик» — `numeric`;
  - пропущенные файлы — подпись `px-4 py-3 text-xs`;
  - скелетон — `TableSkeletonRows columns={8}`.
- [ ] «Сравнение», стр. 256–302:
  - пустые абзацы → `EmptyState` («Отметьте в истории два результата»);
  - метрика `font-mono text-mono` → `font-mono text-xs`;
  - A, B, Δ — `numeric`;
  - цвет Δ `text-success` / `text-destructive` оставить: это токены, и смысл знака
    дублируется текстом «+/−».
- [ ] `RunSummary`, стр. 309–339: таблица кита, `code` → `font-mono text-xs`.

### 4.7 Knowledge — `features/knowledge/KnowledgeView.tsx` (L) · вес: большой

- [ ] Плитки, стр. 50–81:
  - сейчас при загрузке их нет вовсе — нужно 4 `MetricTile loading`;
  - иконки: `FileText`, `Puzzle`/`Layers`, `Sparkles`/`Binary`, `HardDrive`;
  - `hint` «эмбеддер не установлен: только BM25» укоротить.
- [ ] «Документы», стр. 83–146:
  - `SectionPanel bodyClassName="p-0"`;
  - Select коллекции в `actions` `size="md"` оставить;
  - таблица кита: источник — `TableText` (`title={doc.title}` → в `TableText`);
  - «Размер» и «Фрагменты» — `numeric`;
  - пустое «Документов нет» не менять;
  - «Показано N из M» → подпись под таблицей.
- [ ] Панели «Добавить» и «Поиск» — пара `grid gap-4 lg:grid-cols-2`. `Unavailable` про
      удаление — во всю ширину, текст эндпоинта не менять.
- [ ] `AddDocuments`, стр. 174–304:
  - форма `flex flex-col gap-4`, поля `flex flex-col gap-2`. Id `k-col`, `k-src`, `k-text`,
    `k-path`, `k-file` и подписи не менять;
  - валидация `toast.error('Выберите файл' | 'Введите текст' | 'Укажите путь')` →
    `FieldError` у соответствующего поля;
  - `Input type="file" className="h-auto py-1"` → `Input type="file"` без подгонки высоты;
    проверить вид глазами;
  - `SegmentedTabs` Файл/Текст/Путь в `actions` панели оставить: кнопка «Текст» (exact)
    нужна e2e;
  - `JobCard` и ошибка запуска (`children`) — как в Models, ошибка запуска тостом.
- [ ] `SearchPanel`, стр. 306–404:
  - ряд «поле + Найти»: форма из одного поля, без «Отмены»;
  - ошибка показывается дважды (`setErr` + `ErrorState compact` + `toast.error`) →
    оставить только `useApiErrorToast('knowledge-search')`;
  - строку «N результатов · режим X · мс» сохранить дословно (e2e ищет `/результатов ·
режим bm25/`) → `text-xs text-muted-foreground`;
  - карточки попаданий, стр. 386–398: `rounded-lg border p-2` → `Card size="sm"` в списке
    `flex flex-col gap-2`. Балл: `title` → `Tooltip`;
  - `SelectTrigger size="sm"` в ряду с `SegmentedTabs compact` — сверить высоты: в одной
    строке одна высота.

### 4.8 Memory — `features/memory/MemoryView.tsx` (L) · вес: малый

- [ ] Плитки, стр. 50–80:
  - иконки: `Brain`, `MessagesSquare`, `Lightbulb`, `Database`;
  - `tone="ok"` → `valueTone="text-success"`;
  - процент заполнения можно отдать через `progress` у `MetricTile` (0–100) вместо `hint`.
- [ ] «Работа памяти», стр. 81–101: `Meter` → chart `Meter`, `KeyValues` → `KeyValueList`.
      Колонка двух `Unavailable`, стр. 102 (`gap-(--gap)`) → `flex flex-col gap-4`.
- [ ] «Кэши», стр. 118–163:
  - таблица кита на 8 колонок `fixed cols`, числовые — `numeric`;
  - «вкл./выкл.» — `Badge`;
  - пусто («Слоёв кэша нет.») → `EmptyState`.

### 4.9 Router — `features/router/RouterView.tsx` (L) · вес: средний

- [ ] Ранний выход «Маршрутизатор недоступен», стр. 41–58: `<Page id="router"><Unavailable
… /></Page>`. Тексты, включая `pinned-model`, не менять.
- [ ] Ошибка, загрузка и «неизвестный формат», стр. 75–86: прямые дети `Page`. Загрузка —
      4 `MetricTile loading` + скелетоны панелей.
- [ ] Плитки, стр. 89–117:
  - иконки: `Split`/`Route` (решений), `TrendingUp`/`ArrowUpRight` (эскалации), `RotateCcw`
    (перепланирования), `Timer` (время решения);
  - `tone="warn"` → `valueTone`;
  - группа «Решений» с «12» не меняется.
- [ ] Четыре панели, стр. 119–192: сетка `lg:grid-cols-2`. `Bars` → `BarList` (×4).
  - «Детекторы», стр. 142: `text-label` → `text-sm font-medium`.
  - Подпись классификатора, стр. 146 → `text-xs text-muted-foreground`, `code` → `font-mono
text-xs`.
  - «Движок и валидация»: `KeyValueList`. Пустой абзац, стр. 187–190 → `EmptyState`
    (пояснение то же).
- [ ] «История решений», стр. 194–249:
  - таблица кита `fixed cols`, запрос — `TableText` (`max-w-72 truncate` + `title` убрать).
    Текст «Сколько будет 17 * 23?» должен оставаться видимым;
  - «Решил» — `font-mono text-xs`;
  - «Уверенность» и «Время решения» — `numeric`;
  - «Решений ещё не было» → `EmptyState` с действием «Открыть Playground»
    (`go('playground')`);
  - подпись под таблицей — `px-4 py-3 text-xs text-muted-foreground`.

### 4.10 API — `features/api/ApiView.tsx` (L) · вес: средний

- [ ] Плитки, стр. 65–114:
  - иконки: `Server`, `Link`/`Globe`, `KeyRound`, `Cpu`/`AppWindow`;
  - адрес — моноширинным не нужно, это плитка;
  - `tone` → `valueTone`.
- [ ] «Подключение», стр. 116–197:
  - `KeyValueList` (URL — `font-mono text-xs`);
  - кнопки процесса `size="md"` в ряд `flex flex-wrap gap-2`;
  - форма ключа, стр. 173–195: одно поле + кнопка в ряд, `Input className="w-72"` →
    `min-w-0 flex-1`. `type="password"` и `autoComplete="off"` оставить.
- [ ] «Лимиты», стр. 199–219: `KeyValueList`.
- [ ] Колонка, стр. 221–263 (`gap-(--gap)`) → `flex flex-col gap-4`.
  - `Unavailable` ×2 оставить.
  - «Вывод sidecar»: `<pre>`, стр. 254–259 → блок кода (§2.2 / П4).
  - «Нажмите «Показать».» и «Вывода нет.» → `text-sm text-muted-foreground` или
    `EmptyState`.
- [ ] «Трафик», стр. 265–305:
  - таблица кита: маршрут — `font-mono text-xs`, числа — `numeric`;
  - не-2xx — `text-destructive` только при `> 0`;
  - «Отклонено охраной» — подпись под таблицей.
- [ ] «Документация», стр. 307–369:
  - таблица кита `fixed cols={['10%','40%','50%']}`;
  - метод — `Badge`;
  - путь — `TableText` моноширинным;
  - описание — `TableText`;
  - копирование адреса: `toast.error('Буфер обмена недоступен')` оставить (это не ошибка
    API).

### 4.11 Settings — `features/settings/SettingsView.tsx` (L) · вес: средний

- [ ] Сетка `SPAN.half` ×8 → `grid gap-4 lg:grid-cols-2`. Работает и без демона: экран
      открыт офлайн.
- [ ] Панель «Desktop», стр. 49–109 — паттерн «панель настроек» (DESIGN_RULES §9.6): внутри
      `SectionPanel` строки `SettingRow` вместо ручных `flex justify-between`.
  - «Тема» → `SettingRow title="Тема"` + `SegmentedTabs` (`aria-label="Тема"` сохранить).
  - «Запускать демон при старте», стр. 66–79 → `SettingRow title desc
htmlFor="autostart"` + `ToggleSwitch id="autostart"`. `code` в `desc` → `font-mono
text-xs`.
  - «История Playground», стр. 88–107 → `SettingRow` + `Button variant="destructive"
size="md"`. Очистка — **через `useConfirm({ destructive: true })`**: это необратимо.
    Тест обернуть в `ConfirmProvider` (§1).
  - Браузерный режим, стр. 81–87: строка `desc` или `text-xs text-muted-foreground`.
- [ ] «Общие», стр. 111–136:
  - офлайн «Нет связи с демоном.» → `EmptyState` (icon `Plug`, описание — где подключить).
    Строку с точкой не превращать в точное «Нет связи с демоном»: это имя уже ищет тест
    офлайна;
  - `READ_ONLY_HINT` → `text-xs text-muted-foreground`, `code` → `font-mono text-xs`.
- [ ] Четыре панели значений, стр. 138–230: `KeyValueList`. Длинное значение GPU
      («устройство выбирается в [inference] …») → короче или в `subtitle`.
- [ ] `Unavailable` ×2, стр. 232–243: оставить, прямыми детьми сетки.
- [ ] Импорт `../playground/store` — разрешённое ребро. Не переносить.

### 4.12 Подключение к демону — `daemon/ConnectionPanel.tsx` (L) + офлайн-ветка `app/App.tsx` · вес: малый

- [ ] Шапка панели, стр. 21–38:
  - круг `size-10 rounded-full bg-muted` → ведущая иконка row-card `size-10 rounded-lg
bg-primary/10 text-primary` (или `bg-muted text-muted-foreground` в офлайне);
  - `text-heading` → `text-sm font-semibold`;
  - `text-body` → `text-sm text-muted-foreground`;
  - `{s.error}` оставить в тексте: тест ищет «Демон не отвечает по адресу …»;
  - «Нет связи с демоном» не менять.
- [ ] CORS, стр. 40–53: ручная плашка → `Alert variant="warning"` (роль `note` по умолчанию) со
      сниппетом в блоке кода.
- [ ] Кнопки, стр. 55–77: `size="md"` → `size="lg"`. Это не шапка, а тело панели, и все
      кнопки ряда одного размера.
- [ ] Браузерная форма, стр. 79–101: `<label className="text-label">` → `Label`; `Input
className="w-72"` → `min-w-0 flex-1`. Форма из одного поля — поле и кнопка в ряд.
- [ ] Сведения о бинарнике, стр. 103–127, и журнал `<details>`, стр. 129–141:
  - `text-caption` → `text-xs text-muted-foreground`;
  - `<pre>` → блок кода;
  - `summary` — фокус по §2.2;
  - пути — `font-mono text-xs data-selectable`.
- [ ] `App.tsx`, офлайн-ветка (сейчас `<Page id={section}><Card
className="px-4"><ConnectionPanel/></Card></Page>`): привести к `Card` с собственным
      отступом (`--card-spacing`, без `px-4`), по ширине — `max-w-2xl`. `data-phase` и
      `[data-stat]` = 0 не трогать. **Только агент A** правит `App.tsx`, и только эту ветку.

---

## 5. Разделение на трёх агентов

| Агент | Экраны                                                   | Файлы                                                                                                                                               | Снимки `e2e/screenshots`                                                                                                                                                           |
| ----- | -------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **A** | Dashboard, Hardware, Runtimes, Memory, подключение       | `features/dashboard/*`, `features/hardware/*`, `features/runtimes/*`, `features/memory/*`, `daemon/ConnectionPanel.tsx`, офлайн-ветка `app/App.tsx` | `mock-dashboard`, `offline`, `real-dashboard`, `real-hardware`, `real-runtimes`, `real-memory`                                                                                     |
| **B** | Models + ModelDetailDialog, Knowledge, Benchmark, Router | `features/models/*`, `features/knowledge/*`, `features/benchmark/*`, `features/router/*`                                                            | `mock-model-detail`, `mock-benchmark-compare`, `mock-router`, `real-models`, `real-models-registered`, `real-knowledge`, `real-knowledge-indexed`, `real-benchmark`, `real-router` |
| **C** | Playground (+ MessageMeta), API, Settings                | `features/playground/*`, `features/api/*`, `features/settings/*`                                                                                    | `mock-playground`, `real-playground`, `real-api`, `real-settings`                                                                                                                  |

Самые тяжёлые экраны — Playground (C), Models (B) и Knowledge (B). У A много плиток, но
работа механическая. Если на A останется время, A берёт П4 из §1 отдельным первым коммитом.

### 5.1 Общие файлы — правила против конфликтов

- **`src/architecture.test.ts`**: каждый удаляет из `LEGACY_FILES` / `RAW_CONTROL_FILES`
  **только свои строки**. Других правок в файле нет. Конфликт при слиянии здесь всегда
  тривиальный: соседние удалённые строки, сохранить обе стороны удаления.
- **`src/app/App.tsx`**:
  - `ConfirmProvider` уже смонтирован;
  - офлайн-ветку правит только A;
  - B и C файл не трогают;
  - нужен провайдер или глобальный слушатель — к координатору.
- **`src/components/*`** (`Page.tsx`, `data.tsx`, `states.tsx`, `JobCard.tsx`, `errors.ts`)
  — общие композиты, экранные агенты их **не редактируют**:
  - `PageGrid`, `SPAN` и `data.tsx` удаляются только в финальной уборке (§6);
  - понадобился новый общий доменный композит — новый файл в `components/` с уникальным
    именем, о нём сказать в PR;
  - понадобилась правка существующего — к координатору.
- **`src/shared/ui/*`** (кит) — не правится в экранных PR. Пробел кита — к координатору
  (см. §1), а на экране пока ближайший компонент кита.
- **`src/features/screens.test.tsx`** — общий файл тестов. Правьте только `describe`
  своего экрана. Оборачивание в `ConfirmProvider` делайте локально в своём `render`.
- **`src/app/sections.ts`** — подписи и подзаголовки не менять: это контракт e2e и шапок.
- **`src/styles/*`**, `shared/lib/utils.ts` — не трогать до уборки.
- **`e2e/*.ts`** — селекторы не менять. Если селектор действительно мешает переводу —
  сначала вопрос координатору.
- **Снимки e2e** — коммитить только свои (таблица выше).

---

## 6. Финальная уборка (после того как оба ратчета пусты)

Отдельный PR координатора, когда `LEGACY_FILES` и `RAW_CONTROL_FILES` пусты:

- [ ] Удалить `src/styles/legacy.css` и его `@import` в `src/styles/index.css`.
- [ ] Удалить расширение twMerge для старых ролей в `src/shared/lib/utils.ts`, а с ним
      соответствующие проверки в `utils.test.ts`.
- [ ] Удалить `PageGrid` и `SPAN` из `src/components/Page.tsx`, удалить
      `src/components/data.tsx`.
- [ ] Проверить `components/states.tsx`: `LoadingBlock` по умолчанию рисует строки. Если
      все экраны перешли на скелетоны формы, оставить его только как запасной вариант
      `QueryView`.
- [ ] В `architecture.test.ts` превратить ратчеты в жёсткие запреты:
  - `LEGACY` — ни одного вхождения во всём `src`;
  - `LEGACY_FILES` и `LEGACY_HOMES` удалить;
  - `RAW_CONTROL` — только `RAW_CONTROL_HOMES`.
- [ ] `grep -rn "min-\[\|@min-\|@container" src`: произвольных брейкпойнтов и container
      queries от старой сетки быть не должно.
- [ ] Перегенерировать все снимки `e2e/screenshots`, включая `real-*` с бинарником
      `jafari-nano`.
- [ ] `DESIGN_RULES.md`: убрать раздел о временном слое и ратчетах. Этот файл удалить или
      пометить «выполнено». В `docs/phases/PHASE-12.md` — строка о завершении перевода.
- [ ] Все проверки §0.2 зелёные.
