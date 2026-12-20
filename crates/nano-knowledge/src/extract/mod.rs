//! Document type detection and text extraction.
//!
//! Every extractor returns an [`ExtractedDoc`]: the canonical plain text (citation
//! offsets refer to it) plus heading positions for the chunker. Extractors never panic
//! on malformed input; PDF parsing additionally runs in a child process ([`pdf`]).

pub mod docx;
pub mod html;
pub mod pdf;
pub mod text;

use nano_core::{NanoError, NanoResult};
use serde::{Deserialize, Serialize};

/// Supported document formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DocType {
    Text,
    Markdown,
    Html,
    Docx,
    Pdf,
}

impl DocType {
    pub fn as_str(self) -> &'static str {
        match self {
            DocType::Text => "text",
            DocType::Markdown => "markdown",
            DocType::Html => "html",
            DocType::Docx => "docx",
            DocType::Pdf => "pdf",
        }
    }

    pub fn parse(s: &str) -> Option<DocType> {
        Some(match s {
            "text" => DocType::Text,
            "markdown" => DocType::Markdown,
            "html" => DocType::Html,
            "docx" => DocType::Docx,
            "pdf" => DocType::Pdf,
            _ => return None,
        })
    }

    /// Extensions accepted by directory ingestion.
    pub fn from_extension(ext: &str) -> Option<DocType> {
        Some(match ext.to_ascii_lowercase().as_str() {
            "txt" | "text" | "log" | "csv" | "tsv" | "rst" => DocType::Text,
            "md" | "markdown" | "mdown" => DocType::Markdown,
            "html" | "htm" | "xhtml" => DocType::Html,
            "docx" => DocType::Docx,
            "pdf" => DocType::Pdf,
            _ => return None,
        })
    }
}

/// A heading (or page marker) at a byte offset of [`ExtractedDoc::text`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Heading {
    pub offset: usize,
    /// 1..=6 for headings; 0 for page markers (shown in the path, never force a break).
    pub level: u8,
    pub title: String,
}

/// Extracted plain text with structure hints.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtractedDoc {
    pub text: String,
    pub headings: Vec<Heading>,
    pub title: Option<String>,
}

/// Limits applied during extraction (decompression bombs, runaway output).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtractLimits {
    /// Max decompressed bytes read from one archive member (DOCX XML).
    pub max_decompressed_bytes: u64,
    /// Max extracted text bytes per document.
    pub max_text_bytes: usize,
    /// Max entries in an archive.
    pub max_archive_entries: usize,
}

impl Default for ExtractLimits {
    fn default() -> Self {
        ExtractLimits {
            max_decompressed_bytes: 128 * 1024 * 1024,
            max_text_bytes: 64 * 1024 * 1024,
            max_archive_entries: 10_000,
        }
    }
}

const ZIP_MAGIC: &[u8] = b"PK\x03\x04";

/// Detect the format from content first; the extension only disambiguates text
/// flavours (txt/md/html). A binary extension with mismatching content is rejected.
pub fn detect(bytes: &[u8], name: &str) -> NanoResult<DocType> {
    let ext = std::path::Path::new(name).extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    let claimed = DocType::from_extension(&ext);
    let head = &bytes[..bytes.len().min(1024)];
    let detected = if find(head, b"%PDF-").is_some() {
        DocType::Pdf
    } else if bytes.starts_with(ZIP_MAGIC) {
        if claimed == Some(DocType::Docx) || docx::looks_like_docx(bytes) {
            DocType::Docx
        } else {
            return Err(NanoError::Unsupported(format!("`{name}`: ZIP archives other than .docx are not supported")));
        }
    } else if let Some(kind) = binary_magic(bytes) {
        return Err(NanoError::Unsupported(format!("`{name}`: {kind} files are not supported")));
    } else {
        match claimed {
            Some(DocType::Pdf) | Some(DocType::Docx) => {
                return Err(NanoError::InvalidInput(format!("`{name}`: content does not match the .{ext} extension")));
            }
            Some(DocType::Html) => DocType::Html,
            Some(DocType::Markdown) => DocType::Markdown,
            _ if html::sniff(head) => DocType::Html,
            _ => DocType::Text,
        }
    };
    if detected == DocType::Pdf && claimed.is_some_and(|c| c != DocType::Pdf) {
        return Err(NanoError::InvalidInput(format!("`{name}`: PDF content behind a .{ext} extension")));
    }
    Ok(detected)
}

/// Extract text from a non-PDF document (PDF goes through [`pdf::PdfExtractor`]).
pub fn extract_non_pdf(kind: DocType, bytes: &[u8], limits: &ExtractLimits) -> NanoResult<ExtractedDoc> {
    let doc = match kind {
        DocType::Text => text::extract_plain(&decode_text(bytes)?),
        DocType::Markdown => text::extract_markdown(&decode_text(bytes)?),
        DocType::Html => html::extract(&decode_text(bytes)?),
        DocType::Docx => docx::extract(bytes, limits)?,
        DocType::Pdf => return Err(NanoError::Internal("PDF must go through PdfExtractor".into())),
    };
    if doc.text.len() > limits.max_text_bytes {
        return Err(NanoError::ResourceExhausted(format!(
            "extracted text is {} bytes, limit {}",
            doc.text.len(),
            limits.max_text_bytes
        )));
    }
    Ok(doc)
}

/// [`extract_non_pdf`] for a buffer the caller gives away: text formats decode it in
/// place (valid UTF-8 is not copied) and the raw bytes are freed before the canonical
/// text is built, so a large `.txt` costs about two copies at the peak, not four.
pub fn extract_non_pdf_owned(kind: DocType, bytes: Vec<u8>, limits: &ExtractLimits) -> NanoResult<ExtractedDoc> {
    let doc = match kind {
        DocType::Text => text::extract_plain(&decode_text_owned(bytes)?),
        DocType::Markdown => text::extract_markdown(&decode_text_owned(bytes)?),
        DocType::Html => html::extract(&decode_text_owned(bytes)?),
        other => return extract_non_pdf(other, &bytes, limits),
    };
    if doc.text.len() > limits.max_text_bytes {
        return Err(NanoError::ResourceExhausted(format!(
            "extracted text is {} bytes, limit {}",
            doc.text.len(),
            limits.max_text_bytes
        )));
    }
    Ok(doc)
}

/// [`decode_text`] that reuses the buffer for UTF-8 input.
pub fn decode_text_owned(mut bytes: Vec<u8>) -> NanoResult<String> {
    if bytes.starts_with(b"\xEF\xBB\xBF") {
        bytes.drain(..3);
        return String::from_utf8(bytes).map_err(|_| NanoError::InvalidInput("invalid UTF-8 after BOM".into()));
    }
    if bytes.starts_with(b"\xFF\xFE") || bytes.starts_with(b"\xFE\xFF") {
        return decode_text(&bytes);
    }
    if bytes.contains(&0) {
        return Err(NanoError::Unsupported("binary content (NUL bytes) is not a text document".into()));
    }
    match String::from_utf8(bytes) {
        Ok(s) => Ok(s),
        Err(e) => Ok(decode_cp1251(e.as_bytes())),
    }
}

/// Decode text bytes: BOM-marked UTF-8/UTF-16, plain UTF-8, then Windows-1251 (common
/// for Russian .txt). Binary data (NUL bytes) is rejected.
pub fn decode_text(bytes: &[u8]) -> NanoResult<String> {
    if let Some(rest) = bytes.strip_prefix(b"\xEF\xBB\xBF") {
        return std::str::from_utf8(rest)
            .map(str::to_string)
            .map_err(|_| NanoError::InvalidInput("invalid UTF-8 after BOM".into()));
    }
    if let Some(rest) = bytes.strip_prefix(b"\xFF\xFE") {
        return decode_utf16(rest, u16::from_le_bytes);
    }
    if let Some(rest) = bytes.strip_prefix(b"\xFE\xFF") {
        return decode_utf16(rest, u16::from_be_bytes);
    }
    if bytes.contains(&0) {
        return Err(NanoError::Unsupported("binary content (NUL bytes) is not a text document".into()));
    }
    match std::str::from_utf8(bytes) {
        Ok(s) => Ok(s.to_string()),
        Err(_) => Ok(decode_cp1251(bytes)),
    }
}

fn decode_utf16(bytes: &[u8], f: fn([u8; 2]) -> u16) -> NanoResult<String> {
    let units: Vec<u16> = bytes.as_chunks::<2>().0.iter().map(|c| f(*c)).collect();
    String::from_utf16(&units).map_err(|_| NanoError::InvalidInput("invalid UTF-16".into()))
}

/// Windows-1251 upper half (0x80..=0xFF). 0x98 is unassigned → U+FFFD.
const CP1251_HIGH: [char; 128] = [
    'Ђ', 'Ѓ', '‚', 'ѓ', '„', '…', '†', '‡', '€', '‰', 'Љ', '‹', 'Њ', 'Ќ', 'Ћ', 'Џ', 'ђ', '‘', '’', '“', '”', '•', '–',
    '—', '\u{FFFD}', '™', 'љ', '›', 'њ', 'ќ', 'ћ', 'џ', '\u{A0}', 'Ў', 'ў', 'Ј', '¤', 'Ґ', '¦', '§', 'Ё', '©', 'Є',
    '«', '¬', '\u{AD}', '®', 'Ї', '°', '±', 'І', 'і', 'ґ', 'µ', '¶', '·', 'ё', '№', 'є', '»', 'ј', 'Ѕ', 'ѕ', 'ї', 'А',
    'Б', 'В', 'Г', 'Д', 'Е', 'Ж', 'З', 'И', 'Й', 'К', 'Л', 'М', 'Н', 'О', 'П', 'Р', 'С', 'Т', 'У', 'Ф', 'Х', 'Ц', 'Ч',
    'Ш', 'Щ', 'Ъ', 'Ы', 'Ь', 'Э', 'Ю', 'Я', 'а', 'б', 'в', 'г', 'д', 'е', 'ж', 'з', 'и', 'й', 'к', 'л', 'м', 'н', 'о',
    'п', 'р', 'с', 'т', 'у', 'ф', 'х', 'ц', 'ч', 'ш', 'щ', 'ъ', 'ы', 'ь', 'э', 'ю', 'я',
];

fn decode_cp1251(bytes: &[u8]) -> String {
    bytes.iter().map(|&b| if b < 0x80 { b as char } else { CP1251_HIGH[(b - 0x80) as usize] }).collect()
}

fn binary_magic(bytes: &[u8]) -> Option<&'static str> {
    const MAGICS: &[(&[u8], &str)] = &[
        (b"\x7fELF", "ELF executable"),
        (b"MZ", "Windows executable"),
        (b"\x89PNG", "PNG image"),
        (b"\xFF\xD8\xFF", "JPEG image"),
        (b"GIF8", "GIF image"),
        (b"\xD0\xCF\x11\xE0", "legacy Office (OLE)"),
        (b"\x1F\x8B", "gzip"),
        (b"7z\xBC\xAF", "7z"),
        (b"Rar!", "RAR"),
        (b"RIFF", "RIFF media"),
        (b"SQLite format 3", "SQLite"),
        (b"{\\rtf", "RTF"),
    ];
    MAGICS.iter().find(|(m, _)| bytes.starts_with(m)).map(|(_, k)| *k)
}

pub(crate) fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

/// A structural unit produced by the format-specific parsers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Block {
    Heading(u8, String),
    Para(String),
    /// Start of page N (1-based).
    Page(u32),
}

/// Assemble blocks into the canonical text (blocks separated by a blank line) and
/// record heading offsets in that text.
pub(crate) fn build(blocks: Vec<Block>, title: Option<String>) -> ExtractedDoc {
    let mut b = DocBuilder::with_capacity(0);
    for block in blocks {
        b.push(block);
    }
    b.finish(title)
}

/// Streaming form of [`build`]: blocks are appended as they are parsed, so a large text
/// is never held as a list of paragraphs next to the canonical text (one copy instead of
/// two during extraction).
pub(crate) struct DocBuilder {
    text: String,
    headings: Vec<Heading>,
    pending_page: Option<u32>,
}

impl DocBuilder {
    /// `capacity`: expected text bytes (the source length is a good upper bound for plain
    /// text and Markdown); reserving it avoids the reallocation copies of a growing string.
    pub(crate) fn with_capacity(capacity: usize) -> Self {
        DocBuilder { text: String::with_capacity(capacity), headings: Vec::new(), pending_page: None }
    }

    pub(crate) fn push(&mut self, block: Block) {
        let (level, body) = match block {
            Block::Page(n) => {
                self.pending_page = Some(n);
                return;
            }
            Block::Heading(level, s) => (level.clamp(1, 6), clean_text(&s).replace('\n', " ")),
            Block::Para(s) => (0, clean_text(&s)),
        };
        if body.is_empty() {
            return;
        }
        if !self.text.is_empty() {
            self.text.push_str("\n\n");
        }
        if let Some(n) = self.pending_page.take() {
            self.headings.push(Heading { offset: self.text.len(), level: 0, title: format!("p. {n}") });
        }
        if level > 0 {
            self.headings.push(Heading { offset: self.text.len(), level, title: truncate_chars(&body, 200) });
        }
        self.text.push_str(&body);
    }

    pub(crate) fn finish(self, title: Option<String>) -> ExtractedDoc {
        let title = title.map(|t| truncate_chars(&clean_text(&t).replace('\n', " "), 300)).filter(|t| !t.is_empty());
        ExtractedDoc { text: self.text, headings: self.headings, title }
    }
}

pub(crate) fn truncate_chars(s: &str, max: usize) -> String {
    match s.char_indices().nth(max) {
        Some((i, _)) => s[..i].to_string(),
        None => s.to_string(),
    }
}

/// Canonicalize extracted text: drop control chars (except `\n`, `\t`), CRLF → LF,
/// trim trailing spaces, collapse 3+ newlines. Applied by every extractor so offsets
/// are stable for one stored text.
pub(crate) fn clean_text(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut newlines = 0usize;
    let mut pending_space = false;
    for c in raw.chars() {
        match c {
            '\r' => continue,
            '\n' => {
                pending_space = false;
                newlines += 1;
                continue;
            }
            '\u{feff}' | '\u{fffd}' => continue,
            c if c.is_whitespace() => {
                pending_space = true;
                continue;
            }
            c if c.is_control() => continue,
            _ => {}
        }
        if newlines > 0 {
            if !out.is_empty() {
                out.push_str(if newlines >= 2 { "\n\n" } else { "\n" });
            }
            newlines = 0;
        } else if pending_space && !out.is_empty() {
            out.push(' ');
        }
        pending_space = false;
        out.push(c);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_by_content() {
        assert_eq!(detect(b"%PDF-1.7\n...", "a.pdf").unwrap(), DocType::Pdf);
        assert_eq!(detect(b"hello", "a.txt").unwrap(), DocType::Text);
        assert_eq!(detect(b"# T", "a.md").unwrap(), DocType::Markdown);
        assert_eq!(detect(b"<!DOCTYPE html><p>x", "page").unwrap(), DocType::Html);
        assert!(matches!(detect(b"hello", "a.pdf"), Err(NanoError::InvalidInput(_))));
        assert!(matches!(detect(b"%PDF-1.4", "a.txt"), Err(NanoError::InvalidInput(_))));
        assert!(matches!(detect(b"\x7fELF\x02", "a.txt"), Err(NanoError::Unsupported(_))));
        assert!(matches!(detect(b"PK\x03\x04junk", "a.zip"), Err(NanoError::Unsupported(_))));
    }

    #[test]
    fn decodes_encodings() {
        assert_eq!(decode_text(b"\xEF\xBB\xBFhi").unwrap(), "hi");
        assert_eq!(decode_text(&[0xFF, 0xFE, b'h', 0, b'i', 0]).unwrap(), "hi");
        // "Привет" in Windows-1251.
        assert_eq!(decode_text(&[0xCF, 0xF0, 0xE8, 0xE2, 0xE5, 0xF2]).unwrap(), "Привет");
        assert!(decode_text(b"a\0b").is_err());
    }

    #[test]
    fn cleans_text() {
        assert_eq!(clean_text("a\r\nb  c\u{7}\n\n\n\nd  "), "a\nb c\n\nd");
        assert_eq!(clean_text("\n\n x"), "x");
    }
}
