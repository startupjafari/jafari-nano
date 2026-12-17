import type { Translate } from '../../shared/lib/i18n';
import type { agentsMessages } from './messages';

/** Built-in tools of the daemon with localized texts in `messages.ts` (`tool.<name>.*`). */
export const BUILTIN_TOOLS = [
  'list_models',
  'model_info',
  'hub_search',
  'hub_model',
  'license_check',
  'downloads_status',
  'download_model',
  'optimize_model',
  'job_status',
  'hardware_report',
  'hardware_recommend',
  'knowledge_search',
  'calculate',
  'current_time',
  'chat',
] as const;

type BuiltinTool = (typeof BUILTIN_TOOLS)[number];

const isBuiltin = (name: string): name is BuiltinTool =>
  (BUILTIN_TOOLS as readonly string[]).includes(name);

/**
 * Title and one-line description of a tool in the interface language. The API's `title` and
 * `description` are English (the model reads them); they are the fallback for a tool this
 * version of the Desktop does not know.
 */
export function toolText(
  t: Translate<typeof agentsMessages.ru>,
  tool: { name: string; title: string; description: string },
): { title: string; description: string } {
  if (!isBuiltin(tool.name)) {
    return { title: tool.title || tool.name, description: tool.description };
  }
  return { title: t(`tool.${tool.name}.title`), description: t(`tool.${tool.name}.desc`) };
}
