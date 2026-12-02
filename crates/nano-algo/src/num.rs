//! Exact numbers: big rationals, decimal literal scanning (RU/EN separators), formatting.

use nano_core::Language;
use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use std::collections::HashMap;

pub type Q = BigRational;

/// Upper bound on the size of any number we produce (≈ 5000 decimal digits).
pub const MAX_BITS: u64 = 16_700;
/// Longest pre-period + period shown for a repeating decimal.
const MAX_REPEAT_DIGITS: usize = 60;
/// Largest |exponent| accepted in scientific literals.
const MAX_SCI_EXP: i64 = 400;

pub fn int(n: i64) -> Q {
    Q::from_integer(BigInt::from(n))
}

pub fn pow10(n: u32) -> BigInt {
    num_traits::pow(BigInt::from(10u8), n as usize)
}

pub fn size_bits(q: &Q) -> u64 {
    q.numer().bits() + q.denom().bits()
}

pub fn too_big(q: &Q) -> bool {
    size_bits(q) > MAX_BITS
}

/// Outcome of scanning a numeric literal.
#[derive(Debug, Clone, PartialEq)]
pub enum Scan {
    /// Value (non-negative) and the byte length consumed.
    Num(Q, usize),
    /// The literal is ambiguous (decimal comma vs list/thousands, ...).
    Ambiguous(String),
}

/// Scan an unsigned numeric literal at the start of `s` (which must start with an ASCII
/// digit). Rules:
/// - `.` is the decimal point;
/// - `,` between digits: a decimal comma in Russian text unless exactly three digits
///   follow (ambiguous); a thousands separator in English text when every group has
///   three digits; anything else is ambiguous;
/// - groups separated by a single space (or NBSP/thin space) are thousands when the
///   first group has 1–3 digits and every following group exactly 3 (`1 000 000`),
///   only if `allow_space_groups`;
/// - scientific `1.5e-3` with |exp| ≤ 400.
pub fn scan_number(s: &str, lang: Language, allow_space_groups: bool) -> Scan {
    let b = s.as_bytes();
    let digits_at = |i: usize| -> usize { b[i..].iter().take_while(|c| c.is_ascii_digit()).count() };
    let first = digits_at(0);
    debug_assert!(first > 0);
    let mut int_part = String::from(&s[..first]);
    let mut i = first;
    let mut frac = String::new();

    // Thousands groups with spaces (only for 1-3 leading digits).
    if allow_space_groups && first <= 3 {
        let mut j = i;
        let mut groups = String::new();
        loop {
            let (sep_len, ok) = space_sep(&s[j..]);
            if !ok {
                break;
            }
            let k = j + sep_len;
            if k < b.len() && digits_at(k) == 3 && !(k + 3 < b.len() && is_num_continuation(b[k + 3])) {
                groups.push_str(&s[k..k + 3]);
                j = k + 3;
            } else {
                break;
            }
        }
        if !groups.is_empty() {
            int_part.push_str(&groups);
            i = j;
        }
    }

    // Comma between digits.
    if i + 1 < b.len() && b[i] == b',' && b[i + 1].is_ascii_digit() {
        match lang {
            Language::Ru => {
                let n = digits_at(i + 1);
                if n == 3 {
                    return Scan::Ambiguous(format!(
                        "`{}` is ambiguous: decimal comma or thousands separator",
                        &s[..i + 1 + n]
                    ));
                }
                frac.push_str(&s[i + 1..i + 1 + n]);
                i += 1 + n;
                if i + 1 < b.len() && b[i] == b',' && b[i + 1].is_ascii_digit() {
                    return Scan::Ambiguous("several commas inside a number".into());
                }
            }
            Language::En => {
                if first > 3 {
                    return Scan::Ambiguous(format!("`{}` is not a valid thousands grouping", &s[..i + 2]));
                }
                while i + 1 < b.len() && b[i] == b',' && b[i + 1].is_ascii_digit() {
                    let n = digits_at(i + 1);
                    if n != 3 {
                        return Scan::Ambiguous(format!(
                            "`{}` is ambiguous: comma is not a thousands separator here",
                            &s[..i + 1 + n]
                        ));
                    }
                    int_part.push_str(&s[i + 1..i + 4]);
                    i += 4;
                }
            }
            _ => {
                return Scan::Ambiguous("a comma inside a number is ambiguous without a known language".into());
            }
        }
    }

    // Decimal point.
    if frac.is_empty() && i + 1 < b.len() && b[i] == b'.' && b[i + 1].is_ascii_digit() {
        let n = digits_at(i + 1);
        frac.push_str(&s[i + 1..i + 1 + n]);
        i += 1 + n;
        if i + 1 < b.len() && (b[i] == b'.' || b[i] == b',') && b[i + 1].is_ascii_digit() {
            return Scan::Ambiguous("several separators inside a number (a date or a version?)".into());
        }
    }

    // Exponent.
    let mut exp: i64 = 0;
    if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
        let mut j = i + 1;
        let mut neg = false;
        if j < b.len() && (b[j] == b'+' || b[j] == b'-') {
            neg = b[j] == b'-';
            j += 1;
        }
        let n = if j < b.len() { digits_at(j) } else { 0 };
        if n > 0 && !(j + n < b.len() && (b[j + n] as char).is_alphabetic()) {
            let e: i64 = s[j..j + n].parse().unwrap_or(i64::MAX);
            if e > MAX_SCI_EXP {
                return Scan::Ambiguous("exponent too large".into());
            }
            exp = if neg { -e } else { e };
            i = j + n;
        }
    }
    Scan::Num(decimal_to_q(&int_part, &frac, exp), i)
}

fn is_num_continuation(c: u8) -> bool {
    c.is_ascii_digit()
}

/// Length of a single thousands-separator space at the start of `s`.
fn space_sep(s: &str) -> (usize, bool) {
    let mut it = s.chars();
    match it.next() {
        Some(c @ (' ' | '\u{a0}' | '\u{202f}' | '\u{2009}')) => (c.len_utf8(), true),
        _ => (0, false),
    }
}

/// `int.frac × 10^exp` as an exact rational.
pub fn decimal_to_q(int_part: &str, frac: &str, exp: i64) -> Q {
    let mut digits = String::with_capacity(int_part.len() + frac.len());
    digits.push_str(int_part);
    digits.push_str(frac);
    let n: BigInt = digits.parse().unwrap_or_else(|_| BigInt::zero());
    let scale = exp - frac.len() as i64;
    if scale >= 0 { Q::from_integer(n * pow10(scale as u32)) } else { Q::new(n, pow10((-scale) as u32)) }
}

/// Parse a plain decimal string like `-12.5`, `3`, `1e3` (used for JSON numbers and
/// datasets). Returns `None` on anything else.
pub fn parse_plain(s: &str) -> Option<Q> {
    let (neg, rest) = match s.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, s),
    };
    let (mant, exp) = match rest.find(['e', 'E']) {
        Some(p) => {
            let e: i64 = rest[p + 1..].trim_start_matches('+').parse().ok()?;
            if e.abs() > MAX_SCI_EXP {
                return None;
            }
            (&rest[..p], e)
        }
        None => (rest, 0),
    };
    let (ip, fp) = match mant.split_once('.') {
        Some((a, b)) => (a, b),
        None => (mant, ""),
    };
    if ip.is_empty() || !ip.bytes().all(|c| c.is_ascii_digit()) || !fp.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    if mant.contains('.') && fp.is_empty() {
        return None;
    }
    let q = decimal_to_q(ip, fp, exp);
    Some(if neg { -q } else { q })
}

/// True when `q` has a finite decimal expansion.
pub fn is_terminating(q: &Q) -> bool {
    let (_, _, rest) = split_2_5(q.denom());
    rest.is_one()
}

fn split_2_5(d: &BigInt) -> (u32, u32, BigInt) {
    let mut d = d.abs();
    let two = BigInt::from(2u8);
    let five = BigInt::from(5u8);
    let mut a = 0;
    let mut b = 0;
    while !d.is_zero() && d.is_even() {
        d /= &two;
        a += 1;
    }
    while !d.is_zero() && (&d % &five).is_zero() {
        d /= &five;
        b += 1;
    }
    (a, b, d)
}

/// Exact decimal string of a terminating rational (`None` otherwise).
pub fn to_decimal(q: &Q) -> Option<String> {
    let (a, b, rest) = split_2_5(q.denom());
    if !rest.is_one() {
        return None;
    }
    let k = a.max(b);
    let scaled = q.numer() * pow10(k) / q.denom();
    Some(insert_point(&scaled, k as usize))
}

/// `n / 10^places` written as a decimal with exactly `places` fraction digits.
fn insert_point(n: &BigInt, places: usize) -> String {
    let neg = n.is_negative();
    let mut digits = n.abs().to_string();
    if places == 0 {
        return if neg { format!("-{digits}") } else { digits };
    }
    if digits.len() <= places {
        let pad = places + 1 - digits.len();
        digits.insert_str(0, &"0".repeat(pad));
    }
    let (ip, fp) = digits.split_at(digits.len() - places);
    format!("{}{ip}.{fp}", if neg { "-" } else { "" })
}

/// Canonical exact rendering: `42`, `0.3`, `10/3 = 3.(3)`, or `p/q` for long periods.
pub fn format_exact(q: &Q) -> String {
    if q.is_integer() {
        return q.numer().to_string();
    }
    if let Some(d) = to_decimal(q) {
        return d;
    }
    let frac = format!("{}/{}", q.numer(), q.denom());
    // Readable periods only (`0.(142857)`); a long period gets a truncated expansion.
    match repeating(q).filter(|r| r.split('.').nth(1).is_some_and(|f| f.len() <= 20)) {
        Some(r) => format!("{frac} = {r}"),
        None => format!("{frac} = {}…", truncate_sig(q, 10)),
    }
}

/// Decimal exponent `e` with `10^e <= |q| < 10^(e+1)` (`q != 0`).
fn dec_exp(q: &Q) -> i64 {
    let a = q.abs();
    let mut e = a.numer().to_string().len() as i64 - a.denom().to_string().len() as i64;
    let pow = |k: i64| -> Q {
        if k >= 0 { Q::from_integer(pow10(k as u32)) } else { Q::new(BigInt::one(), pow10((-k) as u32)) }
    };
    while pow(e) > a {
        e -= 1;
    }
    while pow(e + 1) <= a {
        e += 1;
    }
    e
}

/// The first `sig` significant digits, truncated toward zero (for `…` expansions).
pub fn truncate_sig(q: &Q, sig: u32) -> String {
    if q.is_zero() {
        return "0".into();
    }
    let places = sig as i64 - 1 - dec_exp(q);
    if places <= 0 {
        return q.trunc().numer().to_string();
    }
    let scaled = (q * Q::from_integer(pow10(places as u32))).trunc();
    insert_point(scaled.numer(), places as usize)
}

/// Repeating-decimal notation `3.(3)`, `0.1(6)` when short enough.
pub fn repeating(q: &Q) -> Option<String> {
    let neg = q.is_negative();
    let n = q.numer().abs();
    let d = q.denom().clone();
    let (ip, mut r) = n.div_rem(&d);
    let mut seen: HashMap<BigInt, usize> = HashMap::new();
    let mut digits = String::new();
    while !r.is_zero() {
        if let Some(&pos) = seen.get(&r) {
            let (pre, per) = digits.split_at(pos);
            return Some(format!("{}{ip}.{pre}({per})", if neg { "-" } else { "" }));
        }
        if digits.len() >= MAX_REPEAT_DIGITS {
            return None;
        }
        seen.insert(r.clone(), digits.len());
        r *= 10u8;
        let (dg, rr) = r.div_rem(&d);
        digits.push(char::from(b'0' + dg.to_u8().unwrap_or(0)));
        r = rr;
    }
    None
}

/// Round half away from zero to `places` decimals, always printing exactly `places`.
pub fn round_places(q: &Q, places: u32) -> String {
    let scale = Q::from_integer(pow10(places));
    let x = q * scale;
    let r = round_half_away(&x);
    insert_point(&r, places as usize)
}

/// Round to the nearest integer, ties away from zero.
pub fn round_half_away(x: &Q) -> BigInt {
    let neg = x.is_negative();
    let a = x.abs();
    let floor = a.numer() / a.denom();
    let rem = &a - Q::from_integer(floor.clone());
    let half = Q::new(BigInt::one(), BigInt::from(2u8));
    let r = if rem >= half { floor + 1 } else { floor };
    if neg { -r } else { r }
}

/// Round to `sig` significant digits (ties away from zero), trailing zeros trimmed.
/// Returns the string and whether rounding changed the value.
pub fn round_sig(q: &Q, sig: u32) -> (String, bool) {
    if q.is_zero() {
        return ("0".into(), false);
    }
    let e = dec_exp(q);
    let pow = |k: i64| -> Q {
        if k >= 0 { Q::from_integer(pow10(k as u32)) } else { Q::new(BigInt::one(), pow10((-k) as u32)) }
    };
    let places = sig as i64 - 1 - e;
    let (s, changed) = if places >= 0 {
        let s = round_places(q, places as u32);
        let changed = parse_plain(&s).map(|v| v != *q).unwrap_or(true);
        (s, changed)
    } else {
        let unit = pow(-places);
        let r = round_half_away(&(q / &unit));
        let v = Q::from_integer(r) * unit;
        (v.numer().to_string(), v != *q)
    };
    (trim_zeros(&s), changed)
}

pub fn trim_zeros(s: &str) -> String {
    if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s.to_string() }
}

/// Exact `n`-th root of a rational, or `None` when it is irrational / undefined.
pub fn exact_root(q: &Q, n: u32) -> Option<Q> {
    if n == 0 {
        return None;
    }
    if q.is_negative() && n.is_multiple_of(2) {
        return None;
    }
    let root_int = |x: &BigInt| -> Option<BigInt> {
        let neg = x.is_negative();
        let a = x.abs();
        let r = a.nth_root(n);
        if num_traits::pow(r.clone(), n as usize) == a { Some(if neg { -r } else { r }) } else { None }
    };
    Some(Q::new(root_int(q.numer())?, root_int(q.denom())?))
}

/// `n`-th root of a non-negative rational, rounded half away from zero to `places`
/// decimals. Only called when the root is irrational, so no exact ties can occur.
pub fn root_places(q: &Q, n: u32, places: u32) -> Option<String> {
    if q.is_negative() || n == 0 {
        return None;
    }
    let m = places + 1;
    // floor(root(q) * 10^m) = floor(root(floor(q * 10^(n*m))))
    let scaled = q * Q::from_integer(pow10(n * m));
    let fl = scaled.numer() / scaled.denom();
    let r = fl.nth_root(n);
    let (head, last) = r.div_rem(&BigInt::from(10u8));
    let rounded = if last >= BigInt::from(5u8) { head + 1 } else { head };
    Some(insert_point(&rounded, places as usize))
}

/// Integer power with a size guard.
pub fn checked_pow(base: &Q, exp: i64) -> Option<Q> {
    if exp == 0 {
        return Some(Q::one());
    }
    let bits = base.numer().bits().max(base.denom().bits()).max(1);
    if exp.unsigned_abs().saturating_mul(bits) > MAX_BITS || exp.unsigned_abs() > 100_000 {
        return None;
    }
    let e = i32::try_from(exp).ok()?;
    if base.is_zero() && e < 0 {
        return None;
    }
    Some(num_traits::Pow::pow(base, e))
}

pub fn to_i64(q: &Q) -> Option<i64> {
    if q.is_integer() { q.numer().to_i64() } else { None }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(s: &str) -> Q {
        parse_plain(s).unwrap()
    }

    #[test]
    fn exact_decimal_arithmetic() {
        assert_eq!(format_exact(&(q("0.1") + q("0.2"))), "0.3");
        assert_eq!(format_exact(&(int(10) / int(3))), "10/3 = 3.(3)");
        assert_eq!(format_exact(&(int(1) / int(6))), "1/6 = 0.1(6)");
        assert_eq!(format_exact(&(int(-1) / int(8))), "-0.125");
        assert_eq!(format_exact(&(int(1) / int(97))), "1/97 = 0.01030927835…");
    }

    #[test]
    fn scanning_respects_language() {
        assert_eq!(scan_number("1,5", Language::Ru, true), Scan::Num(q("1.5"), 3));
        assert!(matches!(scan_number("1,500", Language::Ru, true), Scan::Ambiguous(_)));
        assert_eq!(scan_number("1,500", Language::En, true), Scan::Num(q("1500"), 5));
        assert!(matches!(scan_number("1,5", Language::En, true), Scan::Ambiguous(_)));
        assert!(matches!(scan_number("1,5", Language::Unknown, true), Scan::Ambiguous(_)));
        assert_eq!(scan_number("1 000 000 + 1", Language::Unknown, true), Scan::Num(q("1000000"), 9));
        assert_eq!(scan_number("12 34", Language::Unknown, true), Scan::Num(q("12"), 2));
        assert_eq!(scan_number("1.5e-3", Language::Unknown, true), Scan::Num(q("0.0015"), 6));
        assert!(matches!(scan_number("1.2.3", Language::Unknown, true), Scan::Ambiguous(_)));
    }

    #[test]
    fn rounding() {
        assert_eq!(round_places(&q("2.5"), 0), "3");
        assert_eq!(round_places(&q("-2.5"), 0), "-3");
        assert_eq!(round_places(&q("0.125"), 2), "0.13");
        assert_eq!(round_places(&(int(2) / int(3)), 3), "0.667");
        assert_eq!(round_places(&q("1"), 2), "1.00");
        assert_eq!(round_sig(&q("3.10685596118667"), 4), ("3.107".to_string(), true));
        assert_eq!(round_sig(&q("1234567"), 3), ("1230000".to_string(), true));
        assert_eq!(round_sig(&q("0.000123456"), 2), ("0.00012".to_string(), true));
        assert_eq!(round_sig(&q("2.5"), 10), ("2.5".to_string(), false));
    }

    #[test]
    fn roots() {
        assert_eq!(exact_root(&int(144), 2), Some(int(12)));
        assert_eq!(exact_root(&int(-27), 3), Some(int(-3)));
        assert_eq!(exact_root(&int(2), 2), None);
        assert_eq!(exact_root(&(int(9) / int(4)), 2), Some(int(3) / int(2)));
        assert_eq!(root_places(&int(2), 2, 5).as_deref(), Some("1.41421"));
        assert_eq!(root_places(&int(2), 3, 3).as_deref(), Some("1.260"));
        assert_eq!(root_places(&int(10), 2, 0).as_deref(), Some("3"));
    }
}
