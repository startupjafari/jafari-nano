import { useState } from 'react';
import { Scale, TriangleAlert } from 'lucide-react';
import { toast } from 'sonner';

import type { LicenseProvenance, ModelProvenanceResponse } from '../../api/platform';
import { CombinedLicense } from '../../components/License';
import { useApiErrorToast } from '../../components/errors';
import { ErrorState, LoadingBlock } from '../../components/states';
import { useConnection } from '../../daemon/store';
import { useApi } from '../../hooks/useApi';
import { useT } from '../../shared/lib/i18n';
import { Alert, AlertDescription } from '../../shared/ui/alert';
import { Badge } from '../../shared/ui/badge';
import { Button } from '../../shared/ui/button';
import { Checkbox } from '../../shared/ui/checkbox';
import { CodeBlock } from '../../shared/ui/code-block';
import { Label } from '../../shared/ui/label';
import { Tooltip, TooltipContent, TooltipTrigger } from '../../shared/ui/tooltip';
import { modelsMessages } from './messages';

/*
 * Explicit acceptance of a model's license for local use (TD-004). A model whose license
 * requires acceptance (unknown, ambiguous or restrictive) is not routed to and cannot be
 * loaded until somebody accepts it. The panel shows what is being accepted — license name,
 * identification, the original text when the provenance has it, the terms link and the
 * server's verdict for local use — and records the decision only after the user ticks the
 * box and presses the button: `POST /api/v1/license/accept` with `operation: local_use`,
 * which also sets the registry's `license_accepted` flag. Admin only on the daemon; a refusal
 * (non-admin key, a license that forbids local use) is an API error toast.
 */

/** The first original license text along the provenance chain (the model, then its parents). */
export function provenanceLicenseText(node: LicenseProvenance | null | undefined): string | null {
  if (!node) return null;
  if (node.license.text?.trim()) return node.license.text;
  for (const p of node.parents) {
    const text = provenanceLicenseText(p);
    if (text) return text;
  }
  return null;
}

export function LicenseAcceptPanel({
  id,
  prov,
  onAccepted,
}: {
  id: string;
  prov: ModelProvenanceResponse;
  onAccepted: () => void;
}) {
  const t = useT(modelsMessages);
  const client = useConnection((s) => s.client);
  const { show } = useApiErrorToast('license-accept');
  // What local use means under this license, stored decisions included (read-only).
  const verdict = useApi(
    (c, signal) => c.licenseEvaluate({ models: [id], operation: 'local_use' }, { signal }),
    [id],
  );
  const [agreed, setAgreed] = useState(false);
  const [accepting, setAccepting] = useState(false);
  const [accepted, setAccepted] = useState(false);
  const text = provenanceLicenseText(prov.provenance);
  const unknown = prov.identification.identification.kind !== 'known';
  const input = verdict.data?.combined.inputs[0];
  const forbidden = verdict.data?.forbidden ?? false;

  async function accept() {
    if (!client || !agreed) return;
    setAccepting(true);
    try {
      await client.licenseAccept({ models: [id], operation: 'local_use' });
      setAccepted(true);
      toast.success(t('lic.accept.done', { id }));
      onAccepted();
    } catch (e) {
      show(e);
    } finally {
      setAccepting(false);
    }
  }

  return (
    <section
      className="flex flex-col gap-4 rounded-lg border border-warning/40 p-4"
      aria-label={t('lic.accept.title')}
      data-license-accept=""
    >
      <div className="flex items-start gap-3">
        <span className="flex size-10 shrink-0 items-center justify-center rounded-lg bg-warning/15 text-warning">
          <Scale className="size-5" aria-hidden />
        </span>
        <div className="flex min-w-0 flex-col gap-1">
          <h3 className="text-sm font-semibold">{t('lic.accept.title')}</h3>
          <p className="text-sm text-muted-foreground">{t('lic.accept.intro')}</p>
        </div>
      </div>

      {unknown && (
        <Alert variant="warning">
          <TriangleAlert aria-hidden />
          <AlertDescription>
            <p>{t('lic.accept.unknown')}</p>
          </AlertDescription>
        </Alert>
      )}

      <div className="flex flex-col gap-2">
        <p className="text-sm font-semibold">{t('lic.accept.text')}</p>
        {text ? (
          <CodeBlock className="max-h-72" data-license-text="">
            {text}
          </CodeBlock>
        ) : (
          <p className="text-sm text-muted-foreground">{t('lic.accept.noText')}</p>
        )}
        {input?.source_url && (
          <p className="flex flex-wrap items-center gap-2 text-sm">
            <span>{t('lic.accept.link')}:</span>
            <code className="font-mono text-xs break-all" data-selectable>
              {input.source_url}
            </code>
          </p>
        )}
      </div>

      <div className="flex flex-col gap-2">
        <p className="text-sm font-semibold">{t('lic.accept.verdict')}</p>
        {verdict.error && !verdict.data ? (
          <ErrorState error={verdict.error} onRetry={verdict.refetch} compact />
        ) : !verdict.data ? (
          <LoadingBlock lines={2} />
        ) : (
          <CombinedLicense license={verdict.data.combined} />
        )}
      </div>

      {forbidden ? (
        <p className="text-sm text-destructive">{t('lic.accept.forbidden')}</p>
      ) : (
        <div className="flex flex-col gap-3">
          <div className="flex items-center gap-2">
            <Checkbox
              id="license-accept-check"
              checked={agreed}
              disabled={accepted}
              onCheckedChange={(v) => setAgreed(v === true)}
            />
            <Label htmlFor="license-accept-check">{t('lic.accept.check')}</Label>
          </div>
          <div>
            <Button
              size="md"
              loading={accepting}
              disabled={!client || !agreed || accepted}
              onClick={() => void accept()}
            >
              {t('lic.accept.button')}
            </Button>
          </div>
        </div>
      )}
    </section>
  );
}

/** Table mark of a model held back by an unaccepted license; opens the License tab. */
export function LicensePendingBadge({ onOpen }: { onOpen: () => void }) {
  const t = useT(modelsMessages);
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <Button
          size="sm"
          variant="ghost"
          className="h-auto px-1 py-0.5"
          onClick={onOpen}
          data-license-pending=""
        >
          <Badge variant="warning">
            <Scale className="size-3" aria-hidden />
            {t('lic.badge')}
          </Badge>
        </Button>
      </TooltipTrigger>
      <TooltipContent className="max-w-xs">{t('lic.badgeHint')}</TooltipContent>
    </Tooltip>
  );
}
