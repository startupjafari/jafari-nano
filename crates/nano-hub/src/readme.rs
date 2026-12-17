//! Model card README → short description.
//!
//! Hub READMEs start with YAML front matter, then headings, badges, images, tables of
//! contents. The description shown in a catalog is the first paragraph of plain prose.

/// Longest README prefix we look at (sources fetch at most this many bytes).
pub const README_PREFIX_BYTES: usize = 64 * 1024;
/// Longest description returned (characters).
pub const MAX_DESCRIPTION_CHARS: usize = 1000;

/// Strip a leading `---` … `---` YAML front matter block.
pub fn strip_front_matter(text: &str) -> &str {
    let t = text.trim_start_matches('\u{feff}');
    let Some(rest) = t.strip_prefix("---") else { return t };
    if !rest.starts_with('\n') && !rest.starts_with("\r\n") {
        return t;
    }
    // `rest` starts with the newline after the opening `---`; find the closing line.
    let mut offset = 0;
    for line in rest.split_inclusive('\n') {
        offset += line.len();
        if line.trim_end() == "---" {
            return &rest[offset..];
        }
    }
    t
}

/// First paragraph of prose, or `None` when there is none.
pub fn first_paragraph(text: &str) -> Option<String> {
    let body = strip_front_matter(text);
    let mut para: Vec<&str> = Vec::new();
    let mut in_code = false;
    let mut in_html_comment = false;
    for raw in body.lines() {
        let line = raw.trim();
        if line.starts_with("```") || line.starts_with("~~~") {
            in_code = !in_code;
            if !para.is_empty() {
                break;
            }
            continue;
        }
        if in_code {
            continue;
        }
        if in_html_comment {
            if line.contains("-->") {
                in_html_comment = false;
            }
            continue;
        }
        if line.starts_with("<!--") {
            in_html_comment = !line.contains("-->");
            continue;
        }
        if line.is_empty() || !is_prose(line) {
            if !para.is_empty() {
                break;
            }
            continue;
        }
        para.push(line);
    }
    if para.is_empty() {
        return None;
    }
    let joined = para.join(" ");
    let mut out: String = joined.chars().take(MAX_DESCRIPTION_CHARS).collect();
    if joined.chars().count() > MAX_DESCRIPTION_CHARS {
        out.push('…');
    }
    Some(out)
}

/// A line that reads as text, not as markup scaffolding.
fn is_prose(line: &str) -> bool {
    let starts = |p: &str| line.starts_with(p);
    if starts("#")
        || starts("![")
        || starts("[![")
        || starts("<")
        || starts("|")
        || starts(">")
        || starts("---")
        || starts("===")
        || starts("- ")
        || starts("* ")
        || starts("+ ")
    {
        return false;
    }
    // Numbered list items (tables of contents).
    let digits = line.chars().take_while(char::is_ascii_digit).count();
    if digits > 0 && line[digits..].starts_with(". ") {
        return false;
    }
    // A line that is only a link.
    if starts("[") && line.ends_with(')') && line.contains("](") && !line.contains(" ") {
        return false;
    }
    line.chars().any(char::is_alphabetic)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skips_front_matter_headings_badges_and_toc() {
        let md = "---\nlicense: apache-2.0\nlanguage:\n- en\n---\n\n# Model\n\n![img](x.png)\n\n## Contents\n\n1. [A](#a)\n2. [B](#b)\n\n## Summary\n\nFirst line of prose.\nSecond line.\n\nNext paragraph.";
        assert_eq!(first_paragraph(md).as_deref(), Some("First line of prose. Second line."));
    }

    #[test]
    fn handles_no_front_matter_and_code() {
        assert_eq!(first_paragraph("```\ncode\n```\nHello world").as_deref(), Some("Hello world"));
        assert_eq!(first_paragraph("# only heading"), None);
        assert_eq!(strip_front_matter("---x\nbody"), "---x\nbody");
        assert_eq!(first_paragraph("<!-- c\nd -->\nText").as_deref(), Some("Text"));
    }

    #[test]
    fn caps_length() {
        let long = "a".repeat(5000);
        assert_eq!(first_paragraph(&long).unwrap().chars().count(), MAX_DESCRIPTION_CHARS + 1);
    }
}
