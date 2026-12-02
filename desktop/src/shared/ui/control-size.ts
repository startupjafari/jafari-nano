// Единая размерная шкала интерактивных контролов (§9 FRONTEND_RULES).
//
// Ровно четыре размера на компонент — sm/md/lg/xl — и одна и та же высота у всех
// контролов одного размера: кнопка, поле, селект, датапикер в одной строке (шапка
// страницы, тулбар, форма) выстраиваются по высоте без ручных классов. Ширину задаёт
// содержимое: у контролов нет фиксированной ширины, только высота и отступы.
//
// Jafari Terminal: высоты — токены `--control-*`, псевдонимы шкалы `--h-*` (styles/tokens.css,
// desktop.css), а не веб-шкала StudentHub (32/36/40/44): sm 24 · md 32 · lg 32 · xl 40;
// «обычная» плотность (настройка «Плотность интерфейса») поднимает xs/sm/md на шаг шкалы.
// Отступы и промежутки — кратны 4 px, иконка — 16 px.
// Обёртки Jafari Terminal: кнопка — `md` (обычный контрол), иконка в тулбаре и строке — `sm`,
// поле формы и селект — `lg`. `py-0` у полей: высоту держит токен, а веб-отступ `py-2`
// базового класса не оставил бы тексту места в 24 px.
// Скругление — по размеру (tokens.css): мелкий контрол `sm` — `--r-sm` 4 px, остальные —
// `--r-md` 6 px (`rounded-lg` в базовом классе компонента). Кегль — роль: `text-body`,
// у мелкой кнопки `text-caption`.
export type ControlSize = 'sm' | 'md' | 'lg' | 'xl';

export const CONTROL_SIZES: ControlSize[] = ['sm', 'md', 'lg', 'xl'];

// Контролы с содержимым в строку (кнопка, триггер меню): высота + отступы + размер иконки.
export const CONTROL_SIZE: Record<ControlSize, string> = {
  sm: "h-(--control-sm) gap-1 rounded-sm px-2 text-caption [&_svg:not([class*='size-'])]:size-4",
  md: "h-(--control-md) gap-2 px-3 text-body [&_svg:not([class*='size-'])]:size-4",
  lg: "h-(--control-lg) gap-2 px-4 text-body [&_svg:not([class*='size-'])]:size-4",
  xl: "h-(--control-xl) gap-2 px-4 text-body [&_svg:not([class*='size-'])]:size-4",
};

// Иконочные контролы: квадрат по высоте шкалы, без горизонтальных отступов.
export const CONTROL_SQUARE: Record<ControlSize, string> = {
  sm: "size-(--control-sm) gap-0 rounded-sm px-0 [&_svg:not([class*='size-'])]:size-4",
  md: "size-(--control-md) gap-0 px-0 [&_svg:not([class*='size-'])]:size-4",
  lg: "size-(--control-lg) gap-0 px-0 [&_svg:not([class*='size-'])]:size-4",
  xl: "size-(--control-xl) gap-0 px-0 [&_svg:not([class*='size-'])]:size-4",
};

// Поля ввода и селекты: та же высота, но свои отступы.
export const FIELD_SIZE: Record<ControlSize, string> = {
  sm: 'h-(--control-sm) rounded-sm px-2 py-0 text-body',
  md: 'h-(--control-md) px-3 py-0 text-body',
  lg: 'h-(--control-lg) px-3 py-0 text-body',
  xl: 'h-(--control-xl) px-3 py-0 text-body',
};

// Многострочное поле: высота задаётся содержимым, шкала задаёт минимум.
export const AREA_SIZE: Record<ControlSize, string> = {
  sm: 'min-h-14 px-2 py-1 text-body',
  md: 'min-h-16 px-3 py-2 text-body',
  lg: 'min-h-20 px-3 py-2 text-body',
  xl: 'min-h-28 px-3 py-2 text-body',
};
