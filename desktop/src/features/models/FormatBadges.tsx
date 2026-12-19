import { useT, type Translate } from '../../shared/lib/i18n';
import type { ModelStatus } from '../../api/types';
import { Badge } from '../../shared/ui/badge';
import { Tooltip, TooltipContent, TooltipTrigger } from '../../shared/ui/tooltip';
import { FORMAT_NAMES, isRuntimePending, modelFormat } from './library';
import { modelsMessages } from './messages';
import { VisionBadge } from './Vision';

type T = Translate<typeof modelsMessages.ru>;

export function formatName(t: T, format: string): string {
  if (format === 'remote') return t('format.remote');
  if (format === 'unknown') return t('format.unknown');
  return FORMAT_NAMES[format] ?? format;
}

/** Format badge + the honest "runtime pending" mark for safetensors / JNG. */
export function FormatCell({ m }: { m: ModelStatus }) {
  const t = useT(modelsMessages);
  const format = modelFormat(m.record.spec);
  return (
    <span className="flex min-w-0 flex-wrap items-center gap-1">
      <Badge variant="outline" data-format={format}>
        {formatName(t, format)}
      </Badge>
      {isRuntimePending(m) && <RuntimePendingBadge />}
      <VisionBadge m={m} />
    </span>
  );
}

export function RuntimePendingBadge() {
  const t = useT(modelsMessages);
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <span
          tabIndex={0}
          className="inline-flex rounded-full outline-none focus-visible:ring-4 focus-visible:ring-ring/20"
        >
          <Badge variant="warning" data-runtime-pending="">
            {t('runtimePending')}
          </Badge>
        </span>
      </TooltipTrigger>
      <TooltipContent className="max-w-xs">{t('runtimePendingHint')}</TooltipContent>
    </Tooltip>
  );
}
