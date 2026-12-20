import type { NanoClient } from '../../api/client';
import type { Job, Mode, ModelStatus } from '../../api/types';

/**
 * Chat attachments of the Playground.
 *
 * - Documents (txt, md, html, docx, pdf, other text) are uploaded to
 *   `POST /api/v1/chat/attachments` as soon as they are added; the daemon stores them in the
 *   hidden `_chat` collection for 24 h after the last use and reports whether the file goes
 *   to the model whole (`inline`) or as the fragments relevant to each question (`indexed`).
 *   A chat request names them in `nano.attachments`; the files of earlier messages of the
 *   same dialog are sent again (the daemon decides per request what fits).
 * - Images are not uploaded: they go in the message itself as `image_url` content parts,
 *   and only to a model whose `capabilities` include vision.
 * - «Прочитать целиком» starts `POST /api/v1/knowledge/documents/{id}/digest` (a job) when
 *   the daemon has that route (feature-detected through `/openapi.json`).
 */

/** `POST /api/v1/chat/attachments` result. */
export interface AttachmentInfo {
  id: string;
  name: string;
  bytes: number;
  tokens: number;
  kind: 'inline' | 'indexed';
  expires_at: number;
  doc_type: string;
  chunks: number;
  text_bytes: number;
  mode: Mode;
  inline_limit: number;
  duplicate: boolean;
}

/** An attachment as kept with a sent message (no image data: the history stays small). */
export interface MessageAttachment {
  kind: 'file' | 'image';
  name: string;
  size: number;
  /** Server id (files). */
  id?: string;
  tokens?: number;
  /** How the file went to the model when it was attached. */
  fit?: 'inline' | 'indexed';
  /** Inline limit (tokens) of the mode it was attached in. */
  limit?: number;
  /** Unix seconds (files). */
  expiresAt?: number;
}

/** Attachments of one message (the daemon accepts 8 per request). */
export const MAX_ATTACHMENTS = 8;
/** Pasted text longer than this becomes a `.txt` attachment instead of the message text. */
export const PASTE_AS_FILE_CHARS = 8000;
/** Images are downscaled to this longest side before sending (the daemon may shrink further). */
export const MAX_IMAGE_SIDE = 1024;
/** Images larger than this are refused before reading. */
export const MAX_IMAGE_BYTES = 20 * 1024 * 1024;
/** A file attachment used within this many seconds of its expiry is not carried over. */
const EXPIRY_MARGIN_S = 120;

/** What the file picker offers (the daemon checks the type by content, not by name). */
export const ACCEPT =
  '.txt,.md,.markdown,.html,.htm,.docx,.pdf,.csv,.tsv,.json,.log,.xml,.yaml,.yml,.rst,.tex,text/*,image/png,image/jpeg,image/webp,image/gif';

const IMAGE_EXT = /\.(png|jpe?g|webp|gif|bmp)$/i;

export function isImage(file: Pick<File, 'type' | 'name'>): boolean {
  return file.type.startsWith('image/') || IMAGE_EXT.test(file.name);
}

/** Upload one document; `onProgress` gets the sent share (0..1) while the bytes go out. */
export async function uploadAttachment(
  client: NanoClient,
  file: File,
  mode: Mode,
  opts: { onProgress?: (share: number) => void; signal?: AbortSignal } = {},
): Promise<AttachmentInfo> {
  const q = new URLSearchParams({ name: file.name, mode });
  const res = await client.postFile(`/api/v1/chat/attachments?${q}`, file, {
    signal: opts.signal,
    // Extraction and indexing of a large file finish before the response (≈ 1 MB/s).
    timeoutMs: 600_000,
    onProgress: (sent, total) => opts.onProgress?.(total > 0 ? Math.min(1, sent / total) : 0),
  });
  if (!res.ok) throw await client.errorFrom(res);
  return (await res.json()) as AttachmentInfo;
}

export function deleteAttachment(client: NanoClient, id: string): Promise<unknown> {
  return client.json('DELETE', `/api/v1/chat/attachments/${encodeURIComponent(id)}`);
}

/**
 * The model can read images: `capabilities` names vision (a list with `vision`, or an object
 * with `vision: true`, on the status, the record or the spec). Missing = no.
 */
export function modelHasVision(m: ModelStatus | undefined): boolean {
  if (!m) return false;
  const caps = [
    (m as unknown as { capabilities?: unknown }).capabilities,
    (m.record as unknown as { capabilities?: unknown }).capabilities,
    m.record.spec.capabilities as unknown,
  ];
  return caps.some((c) =>
    Array.isArray(c)
      ? c.includes('vision')
      : typeof c === 'object' && c !== null && (c as { vision?: unknown }).vision === true,
  );
}

/** Images can be sent: the chosen model has vision, or (`auto`) some registered model does. */
export function visionAvailable(models: ModelStatus[], model: string | null): boolean {
  if (model === null) return false;
  if (model === 'auto') return models.some(modelHasVision);
  return modelHasVision(models.find((m) => m.record.spec.id === model));
}

/**
 * File attachments to send with the next message: the new ones first, then those of earlier
 * messages of the dialog that have not expired, without repeats, at most `MAX_ATTACHMENTS`.
 */
export function attachmentIds(
  fresh: string[],
  earlier: (MessageAttachment[] | undefined)[],
  nowS: number,
): string[] {
  const out: string[] = [];
  const push = (id: string | undefined) => {
    if (id && !out.includes(id) && out.length < MAX_ATTACHMENTS) out.push(id);
  };
  fresh.forEach(push);
  for (const list of [...earlier].reverse()) {
    for (const a of list ?? []) {
      if (a.kind === 'file' && (a.expiresAt ?? 0) > nowS + EXPIRY_MARGIN_S) push(a.id);
    }
  }
  return out;
}

/** OpenAI content of a user message: plain text, or text plus `image_url` parts. */
export type UserContent =
  string | ({ type: 'text'; text: string } | { type: 'image_url'; image_url: { url: string } })[];

export function userContent(text: string, images: string[]): UserContent {
  if (images.length === 0) return text;
  return [
    { type: 'text', text },
    ...images.map((url) => ({ type: 'image_url' as const, image_url: { url } })),
  ];
}

function readAsDataUrl(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(String(r.result));
    r.onerror = () => reject(r.error ?? new Error('read failed'));
    r.readAsDataURL(blob);
  });
}

/**
 * The image as a data URL, downscaled to `MAX_IMAGE_SIDE` (EXIF orientation applied by the
 * browser) when the platform can draw it; otherwise the original bytes.
 */
export async function readImage(file: File): Promise<string> {
  if (typeof createImageBitmap === 'function' && typeof document !== 'undefined') {
    try {
      const bmp = await createImageBitmap(file, { imageOrientation: 'from-image' });
      const scale = Math.min(1, MAX_IMAGE_SIDE / Math.max(bmp.width, bmp.height));
      if (scale < 1 || file.size > 2 * 1024 * 1024) {
        const canvas = document.createElement('canvas');
        canvas.width = Math.max(1, Math.round(bmp.width * scale));
        canvas.height = Math.max(1, Math.round(bmp.height * scale));
        const ctx = canvas.getContext('2d');
        if (ctx) {
          ctx.drawImage(bmp, 0, 0, canvas.width, canvas.height);
          bmp.close();
          return canvas.toDataURL(file.type === 'image/png' ? 'image/png' : 'image/jpeg', 0.9);
        }
      }
      bmp.close();
    } catch {
      /* not decodable here: send the original, the daemon validates it */
    }
  }
  return readAsDataUrl(file);
}

/** Per client: does the daemon offer «read the whole document» (`…/digest`)? */
const digestRoute = new WeakMap<NanoClient, Promise<boolean>>();

export const DIGEST_PATH = '/api/v1/knowledge/documents/{id}/digest';

export function digestSupported(client: NanoClient): Promise<boolean> {
  let p = digestRoute.get(client);
  if (!p) {
    p = client
      .openapi()
      .then((doc) => Boolean(doc.paths?.[DIGEST_PATH]?.post))
      .catch(() => false);
    digestRoute.set(client, p);
  }
  return p;
}

/** Result of a finished digest job. */
export interface DigestResult {
  text: string;
  parts?: number;
  tokens_in?: number;
  tokens_out?: number;
  elapsed_ms?: number;
}

export function startDigest(
  client: NanoClient,
  documentId: string,
  body: { mode?: 'fast' | 'standard'; lang?: string; instruction?: string },
): Promise<Job> {
  return client.json<Job>(
    'POST',
    `/api/v1/knowledge/documents/${encodeURIComponent(documentId)}/digest`,
    body,
  );
}

export function digestText(job: Job): string {
  const r = job.result as DigestResult | null;
  return typeof r?.text === 'string' ? r.text : '';
}
