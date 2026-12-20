//! Plain text and Markdown.

use super::{Block, DocBuilder, ExtractedDoc};

/// Paragraphs are separated by blank lines; single newlines are kept.
pub fn extract_plain(s: &str) -> ExtractedDoc {
    let mut blocks = DocBuilder::with_capacity(s.len());
    let mut para = String::new();
    for line in s.lines() {
        if line.trim().is_empty() {
            flush(&mut para, &mut blocks);
        } else {
            para.push_str(line);
            para.push('\n');
        }
    }
    flush(&mut para, &mut blocks);
    blocks.finish(None)
}

/// ATX (`# Title`) and setext (`Title\n===`) headings; `#` lines inside fenced code
/// blocks are not headings. The Markdown source is kept as text (it reads fine in
/// citations and in prompts).
pub fn extract_markdown(s: &str) -> ExtractedDoc {
    let mut blocks = DocBuilder::with_capacity(s.len());
    let mut para = String::new();
    let mut fence: Option<&str> = None;
    let mut title = None;
    for line in s.lines() {
        let trimmed = line.trim_start();
        if let Some(f) = fence {
            para.push_str(line);
            para.push('\n');
            if trimmed.starts_with(f) {
                fence = None;
            }
            continue;
        }
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            fence = Some(&trimmed[..3]);
            para.push_str(line);
            para.push('\n');
            continue;
        }
        if let Some((level, text)) = atx_heading(trimmed) {
            flush(&mut para, &mut blocks);
            if level == 1 && title.is_none() {
                title = Some(text.to_string());
            }
            blocks.push(Block::Heading(level, text.to_string()));
            continue;
        }
        if !para.is_empty() && !para.trim_end().contains('\n') && is_setext_underline(trimmed) {
            let level = if trimmed.starts_with('=') { 1 } else { 2 };
            let text = std::mem::take(&mut para);
            if level == 1 && title.is_none() {
                title = Some(text.trim().to_string());
            }
            blocks.push(Block::Heading(level, text.trim().to_string()));
            continue;
        }
        if line.trim().is_empty() {
            flush(&mut para, &mut blocks);
        } else {
            para.push_str(line);
            para.push('\n');
        }
    }
    flush(&mut para, &mut blocks);
    blocks.finish(title)
}

fn flush(para: &mut String, blocks: &mut DocBuilder) {
    if !para.trim().is_empty() {
        // Not `mem::take`: the paragraph buffer keeps its capacity for the next one.
        blocks.push(Block::Para(para.clone()));
    }
    para.clear();
}

fn atx_heading(line: &str) -> Option<(u8, &str)> {
    let hashes = line.bytes().take_while(|&b| b == b'#').count();
    if !(1..=6).contains(&hashes) {
        return None;
    }
    let rest = &line[hashes..];
    if !rest.is_empty() && !rest.starts_with([' ', '\t']) {
        return None;
    }
    let text = rest.trim().trim_end_matches('#').trim_end();
    if text.is_empty() { None } else { Some((hashes as u8, text)) }
}

fn is_setext_underline(line: &str) -> bool {
    let t = line.trim_end();
    t.len() >= 3 && (t.bytes().all(|b| b == b'=') || t.bytes().all(|b| b == b'-'))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markdown_headings_and_offsets() {
        let md = "# Guide\n\nIntro text.\n\n## Install\n\nRun it.\n```\n# not a heading\n```\n\nSetup\n-----\nDone.";
        let d = extract_markdown(md);
        assert_eq!(d.title.as_deref(), Some("Guide"));
        let titles: Vec<_> = d.headings.iter().map(|h| (h.level, h.title.as_str())).collect();
        assert_eq!(titles, vec![(1, "Guide"), (2, "Install"), (2, "Setup")]);
        for h in &d.headings {
            assert!(d.text[h.offset..].starts_with(&h.title));
        }
        assert!(d.text.contains("# not a heading"));
    }

    #[test]
    fn plain_paragraphs() {
        let d = extract_plain("a\nb\n\n\n\nc  d\r\n");
        assert_eq!(d.text, "a\nb\n\nc d");
        assert!(d.headings.is_empty());
    }
}
