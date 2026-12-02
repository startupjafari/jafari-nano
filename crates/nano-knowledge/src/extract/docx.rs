//! DOCX → text: ZIP (deflate only) + streaming XML (`quick-xml`, no DTD/entity
//! expansion). Reads `word/document.xml` and, for heading detection, `word/styles.xml`.
//!
//! Decompression-bomb defences: entry-count cap, declared-size check, and a hard cap
//! on bytes actually inflated (`Read::take`), whatever the headers claim.

use super::{Block, ExtractLimits, ExtractedDoc, build};
use nano_core::{NanoError, NanoResult};
use quick_xml::Reader;
use quick_xml::events::Event;
use std::collections::HashMap;
use std::io::{Cursor, Read};

const DOCUMENT: &str = "word/document.xml";
const STYLES: &str = "word/styles.xml";
const CORE: &str = "docProps/core.xml";

/// True when the ZIP central directory lists `word/document.xml`.
pub fn looks_like_docx(bytes: &[u8]) -> bool {
    zip::ZipArchive::new(Cursor::new(bytes)).map(|mut z| z.by_name(DOCUMENT).is_ok()).unwrap_or(false)
}

fn bad(msg: impl Into<String>) -> NanoError {
    NanoError::InvalidInput(format!("docx: {}", msg.into()))
}

/// Read one member with a hard limit on inflated bytes.
fn read_member(
    zip: &mut zip::ZipArchive<Cursor<&[u8]>>,
    name: &str,
    limits: &ExtractLimits,
) -> NanoResult<Option<Vec<u8>>> {
    let file = match zip.by_name(name) {
        Ok(f) => f,
        Err(zip::result::ZipError::FileNotFound) => return Ok(None),
        Err(e) => return Err(bad(format!("{name}: {e}"))),
    };
    if file.encrypted() {
        return Err(NanoError::Unsupported("docx: encrypted documents are not supported".into()));
    }
    if file.size() > limits.max_decompressed_bytes {
        return Err(NanoError::ResourceExhausted(format!(
            "docx: {name} declares {} bytes uncompressed, limit {}",
            file.size(),
            limits.max_decompressed_bytes
        )));
    }
    let mut out = Vec::new();
    let mut limited = file.take(limits.max_decompressed_bytes + 1);
    limited.read_to_end(&mut out).map_err(|e| bad(format!("{name}: {e}")))?;
    if out.len() as u64 > limits.max_decompressed_bytes {
        return Err(NanoError::ResourceExhausted(format!(
            "docx: {name} inflates beyond {} bytes (decompression bomb?)",
            limits.max_decompressed_bytes
        )));
    }
    Ok(Some(out))
}

pub fn extract(bytes: &[u8], limits: &ExtractLimits) -> NanoResult<ExtractedDoc> {
    let mut zip = zip::ZipArchive::new(Cursor::new(bytes)).map_err(|e| bad(format!("not a ZIP archive: {e}")))?;
    if zip.len() > limits.max_archive_entries {
        return Err(NanoError::ResourceExhausted(format!(
            "docx: {} archive entries, limit {}",
            zip.len(),
            limits.max_archive_entries
        )));
    }
    let doc = read_member(&mut zip, DOCUMENT, limits)?.ok_or_else(|| bad("no word/document.xml"))?;
    let styles = match read_member(&mut zip, STYLES, limits)? {
        Some(s) => heading_styles(&s),
        None => HashMap::new(),
    };
    let title = read_member(&mut zip, CORE, limits)?.and_then(|c| core_title(&c));
    let blocks = parse_document(&doc, &styles, limits.max_text_bytes)?;
    Ok(build(blocks, title))
}

fn local(name: &str) -> &str {
    name.rfind(':').map_or(name, |p| &name[p + 1..])
}

fn attr_val(e: &quick_xml::events::BytesStart<'_>, key: &str) -> Option<String> {
    e.attributes().flatten().find(|a| local(a.key.as_ref()) == key).map(|a| a.value.into_owned())
}

/// Heading level from a style name / outline level: "heading 1".."heading 9", "Title".
fn level_from_style_name(name: &str) -> Option<u8> {
    let n = name.to_ascii_lowercase();
    if n == "title" {
        return Some(1);
    }
    let digits = n.strip_prefix("heading")?.trim();
    digits.parse::<u8>().ok().filter(|d| (1..=9).contains(d)).map(|d| d.min(6))
}

/// styleId → heading level, from `word/styles.xml` (style names are English even in
/// localized Word; outline levels are used as a fallback).
fn heading_styles(xml: &[u8]) -> HashMap<String, u8> {
    let mut map = HashMap::new();
    let mut reader = Reader::from_reader(xml);
    let mut buf = Vec::new();
    let mut cur_id: Option<String> = None;
    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(e)) | Ok(Event::Empty(e)) => match local(e.name().as_ref()) {
                "style" => cur_id = attr_val(&e, "styleId"),
                "name" => {
                    if let (Some(id), Some(v)) = (&cur_id, attr_val(&e, "val"))
                        && let Some(l) = level_from_style_name(&v)
                    {
                        map.insert(id.clone(), l);
                    }
                }
                "outlineLvl" => {
                    if let (Some(id), Some(v)) = (&cur_id, attr_val(&e, "val"))
                        && let Ok(l) = v.parse::<u8>()
                        && l < 9
                    {
                        map.entry(id.clone()).or_insert((l + 1).min(6));
                    }
                }
                _ => {}
            },
            Ok(Event::End(e)) if local(e.name().as_ref()) == "style" => cur_id = None,
            Ok(Event::Eof) | Err(_) => break,
            _ => {}
        }
        buf.clear();
    }
    map
}

fn core_title(xml: &[u8]) -> Option<String> {
    let mut reader = Reader::from_reader(xml);
    let mut buf = Vec::new();
    let mut in_title = false;
    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(e)) if local(e.name().as_ref()) == "title" => in_title = true,
            Ok(Event::Text(t)) if in_title => {
                let s = t.to_string();
                return Some(s).filter(|s| !s.trim().is_empty());
            }
            Ok(Event::End(_)) => in_title = false,
            Ok(Event::Eof) | Err(_) => return None,
            _ => {}
        }
        buf.clear();
    }
}

fn parse_document(xml: &[u8], styles: &HashMap<String, u8>, max_text: usize) -> NanoResult<Vec<Block>> {
    let mut reader = Reader::from_reader(xml);
    let mut buf = Vec::new();
    let mut blocks = Vec::new();
    let mut para = String::new();
    let mut level: Option<u8> = None;
    let mut in_text = false;
    let mut total = 0usize;
    loop {
        let ev = reader.read_event_into(&mut buf).map_err(|e| bad(format!("malformed XML: {e}")))?;
        match ev {
            Event::Start(e) => match local(e.name().as_ref()) {
                "t" => in_text = true,
                "p" => {
                    para.clear();
                    level = None;
                }
                "pStyle" => level = level.or_else(|| attr_val(&e, "val").and_then(|v| styles.get(&v).copied())),
                "outlineLvl" => level = level.or_else(|| outline(&e)),
                _ => {}
            },
            Event::Empty(e) => match local(e.name().as_ref()) {
                "tab" => para.push('\t'),
                "br" | "cr" => para.push('\n'),
                "pStyle" => level = level.or_else(|| attr_val(&e, "val").and_then(|v| styles.get(&v).copied())),
                "outlineLvl" => level = level.or_else(|| outline(&e)),
                _ => {}
            },
            Event::Text(t) if in_text => {
                para.push_str(&t);
            }
            Event::GeneralRef(r) if in_text => {
                // Only predefined and numeric references; no DTD entities exist here.
                if let Ok(Some(c)) = r.resolve_char_ref() {
                    para.push(c);
                } else {
                    para.push_str(match &*r {
                        "amp" => "&",
                        "lt" => "<",
                        "gt" => ">",
                        "quot" => "\"",
                        "apos" => "'",
                        _ => "",
                    });
                }
            }
            Event::End(e) => match local(e.name().as_ref()) {
                "t" => in_text = false,
                "p" => {
                    total += para.len();
                    if total > max_text {
                        return Err(NanoError::ResourceExhausted(format!("docx: text exceeds {max_text} bytes")));
                    }
                    let text = std::mem::take(&mut para);
                    blocks.push(match level.take() {
                        Some(l) => Block::Heading(l, text),
                        None => Block::Para(text),
                    });
                }
                _ => {}
            },
            Event::Eof => break,
            _ => {}
        }
        buf.clear();
    }
    if !para.trim().is_empty() {
        blocks.push(Block::Para(para));
    }
    Ok(blocks)
}

fn outline(e: &quick_xml::events::BytesStart<'_>) -> Option<u8> {
    attr_val(e, "val").and_then(|v| v.parse::<u8>().ok()).filter(|l| *l < 9).map(|l| (l + 1).min(6))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::io::Write;

    /// Build a DOCX in memory (shared with integration-style tests in this crate).
    pub(crate) fn make_docx(document_xml: &str, styles_xml: Option<&str>) -> Vec<u8> {
        let mut buf = Cursor::new(Vec::new());
        {
            let mut z = zip::ZipWriter::new(&mut buf);
            let opts = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
            z.start_file("[Content_Types].xml", opts).unwrap();
            z.write_all(b"<Types/>").unwrap();
            z.start_file(DOCUMENT, opts).unwrap();
            z.write_all(document_xml.as_bytes()).unwrap();
            if let Some(s) = styles_xml {
                z.start_file(STYLES, opts).unwrap();
                z.write_all(s.as_bytes()).unwrap();
            }
            z.finish().unwrap();
        }
        buf.into_inner()
    }

    const W: &str = r#"xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main""#;

    #[test]
    fn extracts_paragraphs_and_headings() {
        let doc = format!(
            r#"<?xml version="1.0"?><w:document {W}><w:body>
            <w:p><w:pPr><w:pStyle w:val="1"/></w:pPr><w:r><w:t>Введение</w:t></w:r></w:p>
            <w:p><w:r><w:t xml:space="preserve">Текст &amp; ещё </w:t></w:r><w:r><w:tab/><w:t>текст</w:t></w:r></w:p>
            <w:p><w:pPr><w:outlineLvl w:val="1"/></w:pPr><w:r><w:t>Sub</w:t></w:r></w:p>
            </w:body></w:document>"#
        );
        let styles =
            format!(r#"<w:styles {W}><w:style w:styleId="1"><w:name w:val="heading 1"/></w:style></w:styles>"#);
        let bytes = make_docx(&doc, Some(&styles));
        assert!(looks_like_docx(&bytes));
        let d = extract(&bytes, &ExtractLimits::default()).unwrap();
        assert!(d.text.contains("Текст & ещё \tтекст") || d.text.contains("Текст & ещё текст"), "{}", d.text);
        let hs: Vec<_> = d.headings.iter().map(|h| (h.level, h.title.as_str())).collect();
        assert_eq!(hs, vec![(1, "Введение"), (2, "Sub")]);
    }

    #[test]
    fn rejects_garbage_and_bombs() {
        assert!(extract(b"PK\x03\x04garbage", &ExtractLimits::default()).is_err());
        let big = format!(
            r#"<w:document {W}><w:body><w:p><w:r><w:t>{}</w:t></w:r></w:p></w:body></w:document>"#,
            "a".repeat(2_000_000)
        );
        let bytes = make_docx(&big, None);
        assert!(bytes.len() < 100_000, "highly compressible");
        let tight = ExtractLimits { max_decompressed_bytes: 1_000_000, ..ExtractLimits::default() };
        assert!(matches!(extract(&bytes, &tight), Err(NanoError::ResourceExhausted(_))));
        let bad_xml = make_docx("<w:document><w:body><w:p><w:t>x</w:p>", None);
        assert!(extract(&bad_xml, &ExtractLimits::default()).is_err());
    }
}
