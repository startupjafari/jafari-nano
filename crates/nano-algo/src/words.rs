//! RU/EN cardinal number words with a strict grammar ("двадцать пять", "one hundred five").
//!
//! Only well-formed sequences are accepted: `пять двадцать` or `сто сто` are rejected, so a
//! word sequence either has exactly one reading or none. Ordinals, fractions ("полтора",
//! "half") and the British "and" inside numbers are not supported (`NotApplicable`).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum W {
    Zero,
    Unit(u64),
    Teen(u64),
    Ten(u64),
    Hundred(u64),
    /// EN "hundred" (multiplies the preceding unit).
    HundredMul,
    Scale(u64),
}

fn classify(w: &str) -> Option<W> {
    use W::*;
    Some(match w {
        "ноль" | "нуль" | "zero" => Zero,
        "один" | "одна" | "одно" | "one" => Unit(1),
        "два" | "две" | "two" => Unit(2),
        "три" | "three" => Unit(3),
        "четыре" | "four" => Unit(4),
        "пять" | "five" => Unit(5),
        "шесть" | "six" => Unit(6),
        "семь" | "seven" => Unit(7),
        "восемь" | "eight" => Unit(8),
        "девять" | "nine" => Unit(9),
        "десять" | "ten" => Teen(10),
        "одиннадцать" | "eleven" => Teen(11),
        "двенадцать" | "twelve" => Teen(12),
        "тринадцать" | "thirteen" => Teen(13),
        "четырнадцать" | "fourteen" => Teen(14),
        "пятнадцать" | "fifteen" => Teen(15),
        "шестнадцать" | "sixteen" => Teen(16),
        "семнадцать" | "seventeen" => Teen(17),
        "восемнадцать" | "eighteen" => Teen(18),
        "девятнадцать" | "nineteen" => Teen(19),
        "двадцать" | "twenty" => Ten(20),
        "тридцать" | "thirty" => Ten(30),
        "сорок" | "forty" => Ten(40),
        "пятьдесят" | "fifty" => Ten(50),
        "шестьдесят" | "sixty" => Ten(60),
        "семьдесят" | "seventy" => Ten(70),
        "восемьдесят" | "eighty" => Ten(80),
        "девяносто" | "ninety" => Ten(90),
        "сто" => Hundred(100),
        "двести" => Hundred(200),
        "триста" => Hundred(300),
        "четыреста" => Hundred(400),
        "пятьсот" => Hundred(500),
        "шестьсот" => Hundred(600),
        "семьсот" => Hundred(700),
        "восемьсот" => Hundred(800),
        "девятьсот" => Hundred(900),
        "hundred" => HundredMul,
        _ => return scale_word(w).map(Scale),
    })
}

/// Scale words (also used after digits: `5 тысяч`, `2 млн`, `3 million`).
pub fn scale_word(w: &str) -> Option<u64> {
    Some(match w {
        "тысяча" | "тысячи" | "тысяч" | "тысячу" | "тыс" | "thousand" => 1_000,
        "миллион" | "миллиона" | "миллионов" | "млн" | "million" => 1_000_000,
        "миллиард" | "миллиарда" | "миллиардов" | "млрд" | "billion" => 1_000_000_000,
        "триллион" | "триллиона" | "триллионов" | "трлн" | "trillion" => {
            1_000_000_000_000
        }
        _ => return None,
    })
}

/// True when `w` is any number word (used to reject half-parsed inputs).
pub fn is_number_word(w: &str) -> bool {
    w.split('-').all(|p| classify(p).is_some())
}

/// Parse the longest well-formed number starting at `words[0]`. Returns the value and
/// the number of words consumed, or `None` when `words[0]` does not start a number.
/// EN hyphenated tens (`twenty-five`) are accepted as a single word.
pub fn parse(words: &[&str]) -> Option<(u64, usize)> {
    // Expand hyphenated EN words into parts while remembering word boundaries.
    let mut parts: Vec<(W, usize)> = Vec::new();
    for (wi, w) in words.iter().enumerate() {
        if w.contains('-') {
            let ps: Vec<&str> = w.split('-').collect();
            // Only "twenty-five" style: Ten-Unit.
            if ps.len() == 2
                && let (Some(W::Ten(t)), Some(W::Unit(u))) = (classify(ps[0]), classify(ps[1]))
                && ps[0].is_ascii()
            {
                parts.push((W::Ten(t), wi));
                parts.push((W::Unit(u), wi));
                continue;
            }
            break;
        }
        match classify(w) {
            Some(c) => parts.push((c, wi)),
            None => break,
        }
    }
    if parts.is_empty() {
        return None;
    }
    if parts[0].0 == W::Zero {
        return Some((0, 1));
    }
    let en = words[0].is_ascii();
    // Parse groups and scales greedily, tracking the last fully valid prefix.
    let mut total: u64 = 0;
    let mut last_scale = u64::MAX;
    let mut i = 0;
    let mut best: Option<(u64, usize)> = None;
    loop {
        let (group, used) = parse_group(&parts[i..], en);
        let after_group = i + used;
        let scale = parts.get(after_group).and_then(|(w, _)| if let W::Scale(s) = w { Some(*s) } else { None });
        match scale {
            Some(s) if s < last_scale => {
                // RU allows a bare scale ("тысяча" = 1000); EN needs a group before it.
                let g = match group {
                    Some(g) => g,
                    None if !en => 1,
                    None => break,
                };
                total = total.checked_add(g.checked_mul(s)?)?;
                last_scale = s;
                i = after_group + 1;
                best = Some((total, parts[i - 1].1 + 1));
                if i >= parts.len() {
                    break;
                }
            }
            Some(_) => break,
            None => {
                if let Some(g) = group {
                    total = total.checked_add(g)?;
                    best = Some((total, parts[after_group - 1].1 + 1));
                }
                break;
            }
        }
    }
    // A partially consumed hyphenated word is not a valid end.
    best.filter(|&(_, n)| n <= words.len())
}

/// One group below 1000. Returns (value, parts used).
fn parse_group(p: &[(W, usize)], en: bool) -> (Option<u64>, usize) {
    let mut i = 0;
    let mut v = 0u64;
    let mut any = false;
    if en {
        if let (Some((W::Unit(u), _)), Some((W::HundredMul, _))) = (p.first(), p.get(1)) {
            v += u * 100;
            i = 2;
            any = true;
        }
    } else if let Some((W::Hundred(h), _)) = p.first() {
        v += h;
        i = 1;
        any = true;
    }
    match p.get(i) {
        Some((W::Teen(t), _)) => {
            v += t;
            i += 1;
            any = true;
        }
        Some((W::Ten(t), _)) => {
            v += t;
            i += 1;
            any = true;
            if let Some((W::Unit(u), _)) = p.get(i) {
                v += u;
                i += 1;
            }
        }
        Some((W::Unit(u), _)) => {
            // EN "five hundred" was handled above; a unit followed by HundredMul here is
            // a malformed sequence like "hundred five hundred".
            if !(en && matches!(p.get(i + 1), Some((W::HundredMul, _)))) {
                v += u;
                i += 1;
                any = true;
            }
        }
        _ => {}
    }
    if any { (Some(v), i) } else { (None, 0) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(s: &str) -> Option<(u64, usize)> {
        let w: Vec<&str> = s.split_whitespace().collect();
        parse(&w)
    }

    #[test]
    fn russian() {
        assert_eq!(p("двадцать пять"), Some((25, 2)));
        assert_eq!(p("сто двадцать три тысячи четыреста пять"), Some((123_405, 6)));
        assert_eq!(p("тысяча"), Some((1000, 1)));
        assert_eq!(p("две тысячи двадцать четыре"), Some((2024, 4)));
        assert_eq!(p("миллион двести тысяч"), Some((1_200_000, 3)));
        assert_eq!(p("ноль"), Some((0, 1)));
        // "пять двадцать" parses only "пять"; the caller then sees a stray number word.
        assert_eq!(p("пять двадцать"), Some((5, 1)));
        assert_eq!(p("плюс"), None);
    }

    #[test]
    fn english() {
        assert_eq!(p("twenty five"), Some((25, 2)));
        assert_eq!(p("twenty-five"), Some((25, 1)));
        assert_eq!(p("one hundred five"), Some((105, 3)));
        assert_eq!(p("three thousand two hundred"), Some((3200, 4)));
        assert_eq!(p("hundred"), None);
        assert_eq!(p("thousand"), None);
        assert_eq!(p("seven million"), Some((7_000_000, 2)));
    }
}
