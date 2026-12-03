//! Model lifecycle state machine (ТЗ §5):
//! `NotInstalled → Downloading → Verifying → Ready → Loading → Loaded ⇄ Busy →
//! Unloading → Ready`, with `Error` reachable from every working state.
//!
//! Persistent states (NotInstalled, Downloading, Verifying, Ready, Error) live in the
//! registry; runtime states (Loading, Loaded, Busy, Unloading) live in the Model Manager.

use nano_core::ModelState;

/// Whether `from → to` is a legal transition. Same-state updates are allowed
/// (download progress, repeated `Busy`).
pub fn can_transition(from: &ModelState, to: &ModelState) -> bool {
    use ModelState::*;
    if std::mem::discriminant(from) == std::mem::discriminant(to) {
        return true;
    }
    matches!(
        (from, to),
        (NotInstalled, Downloading { .. } | Verifying | Error(_))
            | (Downloading { .. }, Verifying | Error(_) | NotInstalled)
            | (Verifying, Ready | Error(_))
            | (Ready, Loading | Verifying | Error(_) | NotInstalled)
            | (Loading, Loaded | Ready | Error(_))
            | (Loaded, Busy | Unloading | Error(_))
            | (Busy, Loaded | Unloading | Error(_))
            | (Unloading, Ready | Error(_))
            | (Error(_), Verifying | Loading | Ready | NotInstalled)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use ModelState::*;

    #[test]
    fn happy_path_is_legal() {
        let path = [
            NotInstalled,
            Downloading { done_bytes: 0, total_bytes: Some(10) },
            Downloading { done_bytes: 5, total_bytes: Some(10) },
            Verifying,
            Ready,
            Loading,
            Loaded,
            Busy,
            Loaded,
            Unloading,
            Ready,
        ];
        for w in path.windows(2) {
            assert!(can_transition(&w[0], &w[1]), "{:?} -> {:?}", w[0], w[1]);
        }
    }

    #[test]
    fn shortcuts_are_illegal() {
        assert!(!can_transition(&NotInstalled, &Loaded));
        assert!(!can_transition(&Ready, &Busy));
        assert!(!can_transition(&Loading, &Busy));
        assert!(!can_transition(&Unloading, &Loaded));
        assert!(!can_transition(&Error("x".into()), &Busy));
        assert!(can_transition(&Busy, &Error("crash".into())));
        assert!(can_transition(&Error("x".into()), &Loading));
    }
}
