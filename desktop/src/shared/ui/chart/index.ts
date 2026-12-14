// Публичный вход набора графиков (StudentHub shared/ui/chart, DESIGN_SYSTEM §12).
//
// Только то, что НЕ тянет библиотеку полотен: палитра, тема, легенда, метр, полосы
// разметкой. Полотна на recharts (линии, столбцы) в Desktop пока не нужны; когда понадобятся,
// они ложатся сюда отдельными файлами и подключаются через `React.lazy`, а не реэкспортом
// отсюда (DESIGN_RULES.md §7).
export { chartPalette, sequentialStep, type ChartPalette } from './palette';
export { BarList } from './bar-list';
export { ChartLegend } from './chart-legend';
export { Meter } from './meter';
export { useChartTheme } from './use-chart-theme';
export { useSeriesToggle } from './use-series-toggle';
export { useReducedMotion } from './use-reduced-motion';
