//! HTML → text. A tolerant single-pass scanner (no DOM, no dependency):
//! `script`/`style`/`noscript`/`template`/`svg`/`math`/`iframe`/`object`/`head`-only
//! content is dropped, block elements become paragraph breaks, `h1`–`h6` become
//! headings, entities are decoded. Malformed markup degrades to "more text", never to
//! a panic or super-linear time.

use super::{Block, ExtractedDoc, build};

/// Elements whose content is never text.
const SKIP: &[&str] = &["script", "style", "noscript", "template", "svg", "math", "iframe", "object", "canvas"];
/// Elements that end a paragraph.
const BLOCK: &[&str] = &[
    "p",
    "div",
    "br",
    "li",
    "ul",
    "ol",
    "tr",
    "table",
    "section",
    "article",
    "header",
    "footer",
    "nav",
    "aside",
    "main",
    "blockquote",
    "pre",
    "hr",
    "dl",
    "dd",
    "dt",
    "figure",
    "figcaption",
    "form",
    "fieldset",
    "address",
    "details",
    "summary",
    "body",
    "html",
    "caption",
    "thead",
    "tbody",
    "tfoot",
];

/// Quick check used by type detection.
pub fn sniff(head: &[u8]) -> bool {
    let s = String::from_utf8_lossy(head).to_ascii_lowercase();
    let t = s.trim_start_matches('\u{feff}').trim_start();
    t.starts_with("<!doctype html") || t.starts_with("<html") || s.contains("<html") || s.contains("<body")
}

pub fn extract(src: &str) -> ExtractedDoc {
    let lower = src.to_ascii_lowercase();
    let b = lower.as_bytes();
    let mut blocks = Vec::new();
    let mut cur = String::new();
    let mut heading: Option<u8> = None;
    let mut title: Option<String> = None;
    let mut pre_depth = 0usize;
    let mut i = 0;
    while i < b.len() {
        if b[i] != b'<' {
            let next = memchr(b'<', &b[i..]).map_or(b.len(), |p| i + p);
            push_text(&mut cur, &src[i..next], pre_depth > 0);
            i = next;
            continue;
        }
        // Comments, doctype, processing instructions.
        if b[i..].starts_with(b"<!--") {
            i = find_from(b, i + 4, b"-->").map_or(b.len(), |p| p + 3);
            continue;
        }
        if b[i..].starts_with(b"<!") || b[i..].starts_with(b"<?") {
            i = memchr(b'>', &b[i..]).map_or(b.len(), |p| i + p + 1);
            continue;
        }
        let closing = b.get(i + 1) == Some(&b'/');
        let name_start = i + 1 + closing as usize;
        let name_end = name_start + b[name_start..].iter().take_while(|c| c.is_ascii_alphanumeric()).count();
        if name_end == name_start {
            // A lone `<` (e.g. "a < b") is text.
            cur.push('<');
            i += 1;
            continue;
        }
        let name = &lower[name_start..name_end];
        let tag_end = tag_end(b, name_end);
        i = tag_end;
        if !closing && SKIP.contains(&name) {
            let close = format!("</{name}");
            i = find_from(b, i, close.as_bytes())
                .map_or(b.len(), |p| memchr(b'>', &b[p..]).map_or(b.len(), |q| p + q + 1));
            continue;
        }
        if name == "title" && !closing {
            let end = find_from(b, i, b"</title").unwrap_or(b.len());
            let t = decode_entities(&src[i..end]);
            if title.is_none() && !t.trim().is_empty() {
                title = Some(t.trim().to_string());
            }
            i = memchr(b'>', &b[end..]).map_or(b.len(), |q| end + q + 1);
            continue;
        }
        if name == "head" && closing {
            continue;
        }
        if let Some(level) = heading_level(name) {
            flush(&mut cur, &mut blocks, heading);
            heading = if closing { None } else { Some(level) };
            continue;
        }
        if name == "pre" {
            pre_depth = if closing { pre_depth.saturating_sub(1) } else { pre_depth + 1 };
        }
        if BLOCK.contains(&name) {
            flush(&mut cur, &mut blocks, heading);
            if name == "li" && !closing {
                cur.push_str("- ");
            }
        } else if (name == "td" || name == "th") && !closing && !cur.trim().is_empty() {
            cur.push_str(" | ");
        }
    }
    flush(&mut cur, &mut blocks, heading);
    build(blocks, title)
}

fn flush(cur: &mut String, blocks: &mut Vec<Block>, heading: Option<u8>) {
    let text = decode_entities(cur);
    if !text.trim().is_empty() && text.trim() != "-" {
        blocks.push(match heading {
            Some(level) => Block::Heading(level, text),
            None => Block::Para(text),
        });
    }
    cur.clear();
}

fn push_text(cur: &mut String, s: &str, pre: bool) {
    if pre {
        cur.push_str(s);
    } else {
        // Source newlines are just whitespace in HTML.
        cur.extend(s.chars().map(|c| if c == '\n' || c == '\r' || c == '\t' { ' ' } else { c }));
    }
}

fn heading_level(name: &str) -> Option<u8> {
    match name {
        "h1" => Some(1),
        "h2" => Some(2),
        "h3" => Some(3),
        "h4" => Some(4),
        "h5" => Some(5),
        "h6" => Some(6),
        _ => None,
    }
}

/// End of a tag (index after `>`), honouring quoted attribute values. An unbalanced
/// quote falls back to the first `>` so one bad attribute cannot swallow the page.
fn tag_end(b: &[u8], from: usize) -> usize {
    let Some(first_gt) = memchr(b'>', &b[from..]).map(|p| from + p) else { return b.len() };
    if !b[from..first_gt].iter().any(|&c| c == b'"' || c == b'\'') {
        return first_gt + 1;
    }
    let mut quote = None;
    let limit = b.len().min(from + 64 * 1024);
    for (j, &c) in b.iter().enumerate().take(limit).skip(from) {
        match (quote, c) {
            (None, b'"' | b'\'') => quote = Some(c),
            (Some(q), c) if c == q => quote = None,
            (None, b'>') => return j + 1,
            _ => {}
        }
    }
    first_gt + 1
}

fn memchr(needle: u8, hay: &[u8]) -> Option<usize> {
    hay.iter().position(|&c| c == needle)
}

fn find_from(hay: &[u8], from: usize, needle: &[u8]) -> Option<usize> {
    if from >= hay.len() {
        return None;
    }
    super::find(&hay[from..], needle).map(|p| from + p)
}

/// Decode character references. Unknown names are kept literally.
pub fn decode_entities(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        rest = &rest[amp..];
        let semi = rest[1..].find(';').map(|p| p + 1).filter(|&p| p <= 12);
        let decoded = semi.and_then(|p| decode_one(&rest[1..p]).map(|c| (c, p + 1)));
        match decoded {
            Some((c, len)) => {
                out.push(c);
                rest = &rest[len..];
            }
            None => {
                out.push('&');
                rest = &rest[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

fn decode_one(name: &str) -> Option<char> {
    if let Some(num) = name.strip_prefix('#') {
        let v = match num.strip_prefix(['x', 'X']) {
            Some(hex) => u32::from_str_radix(hex, 16).ok()?,
            None => num.parse::<u32>().ok()?,
        };
        return char::from_u32(v).filter(|c| *c != '\0');
    }
    Some(match name {
        "amp" => '&',
        "lt" => '<',
        "gt" => '>',
        "quot" => '"',
        "apos" => '\'',
        "nbsp" => '\u{a0}',
        "shy" => '\u{ad}',
        "mdash" => '—',
        "ndash" => '–',
        "hellip" => '…',
        "laquo" => '«',
        "raquo" => '»',
        "lsquo" => '‘',
        "rsquo" => '’',
        "ldquo" => '“',
        "rdquo" => '”',
        "bdquo" => '„',
        "bull" => '•',
        "middot" => '·',
        "copy" => '©',
        "reg" => '®',
        "trade" => '™',
        "euro" => '€',
        "deg" => '°',
        "times" => '×',
        "minus" => '−',
        "plusmn" => '±',
        "le" => '≤',
        "ge" => '≥',
        "ne" => '≠',
        "rarr" => '→',
        "larr" => '←',
        "sect" => '§',
        "para" => '¶',
        "numero" => '№',
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drops_scripts_and_keeps_structure() {
        let html = r#"<!DOCTYPE html><html><head><title>Док &amp; Co</title>
            <style>p { color: red }</style><script>alert("<p>x</p>")</script></head>
            <body><h1>Заголовок</h1><p>Первый&nbsp;абзац &laquo;цитата&raquo;.</p>
            <!-- comment <p>hidden</p> --><ul><li>one</li><li>two</li></ul>
            <h2 class="x>y">Second</h2><p>a < b &unknown; &#x41;&#66;</p></body></html>"#;
        let d = extract(html);
        assert_eq!(d.title.as_deref(), Some("Док & Co"));
        assert!(!d.text.contains("alert") && !d.text.contains("color") && !d.text.contains("hidden"));
        // NBSP is whitespace and is folded to a plain space by the cleaner.
        assert!(d.text.contains("Первый абзац «цитата»."), "{}", d.text);
        assert!(d.text.contains("- one") && d.text.contains("- two"));
        assert!(d.text.contains("a < b &unknown; AB"));
        let hs: Vec<_> = d.headings.iter().map(|h| (h.level, h.title.as_str())).collect();
        assert_eq!(hs, vec![(1, "Заголовок"), (2, "Second")]);
    }

    #[test]
    fn malformed_markup_does_not_panic() {
        for s in
            ["<", "<a", "<a href='x>", "</", "<!--", "<script>", "<p>x<", "&#xFFFFFFFF;", "&#0;", "<h1>t", "<\u{430}>"]
        {
            let _ = extract(s);
        }
        assert_eq!(extract("<p>ok</p><b").text, "ok");
    }
}
