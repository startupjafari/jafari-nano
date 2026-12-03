//! Test helpers: a deterministic toy embedder and builders for PDF/DOCX fixtures.
#![allow(dead_code)]

use nano_core::config::KnowledgeConfig;
use nano_core::{EmbedKind, Embedder, NanoResult};
use nano_knowledge::{KnowledgeStore, PdfExtractor, StoreOptions};
use std::io::Write;
use std::sync::Arc;

/// Hashes lowercase words into 64 buckets: texts sharing words are similar. Lets the
/// dense path run without the real model.
#[derive(Debug)]
pub struct ToyEmbedder;

impl Embedder for ToyEmbedder {
    fn id(&self) -> &str {
        "toy"
    }
    fn dim(&self) -> usize {
        64
    }
    fn embed(&self, texts: &[&str], _kind: EmbedKind) -> NanoResult<Vec<Vec<f32>>> {
        Ok(texts
            .iter()
            .map(|t| {
                let mut v = vec![0f32; 64];
                for w in t.split(|c: char| !c.is_alphanumeric()).filter(|w| w.chars().count() > 2) {
                    let w = w.to_lowercase();
                    let prefix: String = w.chars().take(5).collect();
                    let h =
                        prefix.bytes().fold(1469598103934665603u64, |h, b| (h ^ b as u64).wrapping_mul(1099511628211));
                    v[(h % 64) as usize] += 1.0;
                }
                v
            })
            .collect())
    }
}

pub fn cfg() -> KnowledgeConfig {
    KnowledgeConfig { chunk_tokens: 120, chunk_overlap_tokens: 20, ..KnowledgeConfig::default() }
}

pub fn worker() -> PdfExtractor {
    PdfExtractor::subprocess(env!("CARGO_BIN_EXE_nano-pdf-worker"), Vec::new())
}

pub fn store_with(cfg: KnowledgeConfig) -> KnowledgeStore {
    let opts = StoreOptions { pdf: worker(), ..StoreOptions::default() };
    KnowledgeStore::open_in_memory(cfg, Some(Arc::new(ToyEmbedder)), opts).unwrap()
}

pub fn store() -> KnowledgeStore {
    store_with(cfg())
}

/// Assemble a PDF from object bodies (1-based ids), computing the xref table.
pub fn assemble_pdf(objects: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes());
    for off in offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", objects.len() + 1).as_bytes(),
    );
    out
}

fn stream(dict_extra: &str, data: &[u8]) -> Vec<u8> {
    let mut v = format!("<< /Length {}{} >>\nstream\n", data.len(), dict_extra).into_bytes();
    v.extend_from_slice(data);
    v.extend_from_slice(b"\nendstream");
    v
}

/// One page per entry, ASCII text in Helvetica.
pub fn make_pdf(pages: &[&str]) -> Vec<u8> {
    let n = pages.len();
    // 1 catalog, 2 pages, 3 font, then (page, content) pairs.
    let kids: Vec<String> = (0..n).map(|i| format!("{} 0 R", 4 + 2 * i)).collect();
    let mut objs = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        format!("<< /Type /Pages /Kids [{}] /Count {n} >>", kids.join(" ")).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".to_vec(),
    ];
    for (i, text) in pages.iter().enumerate() {
        objs.push(
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents {} 0 R >>",
                5 + 2 * i
            )
            .into_bytes(),
        );
        let mut content = String::from("BT /F1 12 Tf 72 720 Td 14 TL\n");
        for line in text.lines() {
            let esc = line.replace('\\', "\\\\").replace('(', "\\(").replace(')', "\\)");
            content.push_str(&format!("({esc}) Tj T*\n"));
        }
        content.push_str("ET");
        objs.push(stream("", content.as_bytes()));
    }
    assemble_pdf(&objs)
}

/// A one-page PDF whose content stream is a FlateDecode bomb (`inflated_mb` of spaces).
pub fn make_pdf_bomb(inflated_mb: usize) -> Vec<u8> {
    let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::best());
    let block = vec![b' '; 1024 * 1024];
    for _ in 0..inflated_mb {
        enc.write_all(&block).unwrap();
    }
    let data = enc.finish().unwrap();
    let objs = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [4 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents 5 0 R >>"
            .to_vec(),
        stream(" /Filter /FlateDecode", &data),
    ];
    assemble_pdf(&objs)
}

/// DOCX with one paragraph per entry (`#` prefix = Heading 1).
pub fn make_docx(paras: &[&str]) -> Vec<u8> {
    let mut body = String::new();
    for p in paras {
        let (style, text) = match p.strip_prefix("# ") {
            Some(t) => ("<w:pPr><w:pStyle w:val=\"Heading1\"/></w:pPr>", t),
            None => ("", *p),
        };
        let text = text.replace('&', "&amp;").replace('<', "&lt;");
        body.push_str(&format!("<w:p>{style}<w:r><w:t xml:space=\"preserve\">{text}</w:t></w:r></w:p>"));
    }
    let doc = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>{body}</w:body></w:document>"#
    );
    let styles = r#"<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:style w:styleId="Heading1"><w:name w:val="heading 1"/></w:style></w:styles>"#;
    zip_files(&[
        ("[Content_Types].xml", b"<Types/>".as_slice()),
        ("word/document.xml", doc.as_bytes()),
        ("word/styles.xml", styles.as_bytes()),
    ])
}

pub fn zip_files(files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut buf = std::io::Cursor::new(Vec::new());
    {
        let mut z = zip::ZipWriter::new(&mut buf);
        let opts = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
        for (name, data) in files {
            z.start_file(*name, opts).unwrap();
            z.write_all(data).unwrap();
        }
        z.finish().unwrap();
    }
    buf.into_inner()
}
