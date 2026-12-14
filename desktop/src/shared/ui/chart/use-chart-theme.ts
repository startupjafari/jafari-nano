import { useDocumentTheme } from '../../lib/use-document-theme';
import { chartPalette, type ChartPalette } from './palette';

// Цвета графиков зависят от активной темы: тёмные шаги палитры выбраны под тёмную
// поверхность, автоматическая «инверсия» светлых здесь не годится. В StudentHub тема
// приходит из next-themes, в Desktop — класс `.dark` на <html>.
export function useChartTheme(): { palette: ChartPalette; dark: boolean } {
  const dark = useDocumentTheme() === 'dark';
  return { palette: chartPalette(dark), dark };
}
