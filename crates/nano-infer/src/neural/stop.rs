//! Stop strings (`GenParams::stop`) over streamed text.
//!
//! Text is released as soon as it cannot be the beginning of a stop string: only the
//! longest suffix of the pending text that is a prefix of some stop string is held back.
//! The stop string itself is never emitted, so the streamed deltas always concatenate to
//! the final text.

/// Longest accepted stop string (OpenAI allows 4 stops; their length is not specified).
pub const MAX_STOP_BYTES: usize = 256;

#[derive(Debug, Default)]
pub struct StopStrings {
    stops: Vec<String>,
    pending: String,
}

/// Result of feeding text.
#[derive(Debug, PartialEq, Eq)]
pub struct Fed {
    /// Text safe to emit now.
    pub emit: String,
    /// A stop string was found; generation must end.
    pub stopped: bool,
}

impl StopStrings {
    /// Empty strings are ignored; over-long ones are an input error.
    pub fn new(stops: &[String]) -> Result<Self, String> {
        if let Some(s) = stops.iter().find(|s| s.len() > MAX_STOP_BYTES) {
            return Err(format!("stop string of {} bytes (max {MAX_STOP_BYTES})", s.len()));
        }
        Ok(Self { stops: stops.iter().filter(|s| !s.is_empty()).cloned().collect(), pending: String::new() })
    }

    pub fn feed(&mut self, delta: &str) -> Fed {
        if self.stops.is_empty() {
            return Fed { emit: delta.to_string(), stopped: false };
        }
        self.pending.push_str(delta);
        let hit = self.stops.iter().filter_map(|s| self.pending.find(s.as_str())).min();
        if let Some(pos) = hit {
            let emit = self.pending[..pos].to_string();
            self.pending.clear();
            return Fed { emit, stopped: true };
        }
        let hold = self.held_suffix();
        let cut = self.pending.len() - hold;
        let emit = self.pending[..cut].to_string();
        self.pending.drain(..cut);
        Fed { emit, stopped: false }
    }

    /// Text still held back when generation ends without a stop.
    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.pending)
    }

    /// Length of the longest suffix of `pending` that starts some stop string.
    fn held_suffix(&self) -> usize {
        let p = &self.pending;
        let longest = self.stops.iter().map(String::len).max().unwrap_or(0);
        (1..longest.min(p.len() + 1))
            .rev()
            .find(|&k| p.is_char_boundary(p.len() - k) && self.stops.iter().any(|s| s.starts_with(&p[p.len() - k..])))
            .unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(stops: &[&str], deltas: &[&str]) -> (Vec<String>, bool) {
        let mut s = StopStrings::new(&stops.iter().map(|x| x.to_string()).collect::<Vec<_>>()).unwrap();
        let mut out = Vec::new();
        for d in deltas {
            let f = s.feed(d);
            out.push(f.emit);
            if f.stopped {
                return (out, true);
            }
        }
        out.push(s.finish());
        (out, false)
    }

    #[test]
    fn stop_across_deltas_is_cut_and_never_emitted() {
        let (out, stopped) = run(&["\nUser:"], &["Hello", " world\n", "Us", "er: next"]);
        assert!(stopped);
        assert_eq!(out.concat(), "Hello world");
        // "Hello" is released at once: it cannot start the stop string.
        assert_eq!(out[0], "Hello");
    }

    #[test]
    fn partial_match_that_fails_is_released() {
        let (out, stopped) = run(&["END"], &["the EN", "D", "x"]);
        assert!(stopped);
        assert_eq!(out.concat(), "the ");
        let (out, stopped) = run(&["END"], &["the EN", "d of it"]);
        assert!(!stopped);
        assert_eq!(out.concat(), "the ENd of it");
        assert_eq!(out[0], "the ");
    }

    #[test]
    fn no_stops_passes_through_and_limits_are_checked() {
        assert_eq!(run(&[], &["a", "b"]), (vec!["a".into(), "b".into(), String::new()], false));
        assert!(StopStrings::new(&["x".repeat(MAX_STOP_BYTES + 1)]).is_err());
        let (out, _) = run(&["é!"], &["café", "é", "!"]);
        assert_eq!(out.concat(), "café");
    }
}
