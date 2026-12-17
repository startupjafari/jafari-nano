//! Positioned reads that work on every OS without moving a shared cursor, so one open
//! file can serve concurrent readers.

use std::fs::File;
use std::io;

/// Read a whole small file (a JSON index or config of a downloaded model), refusing
/// anything above `max` bytes before allocating: a hostile multi-GB "config.json" must
/// not exhaust memory. The limit also holds when the file grows while being read.
pub fn read_to_string_capped(path: &std::path::Path, max: u64) -> nano_core::NanoResult<String> {
    use std::io::Read;
    let file = File::open(path)?;
    let len = file.metadata()?.len();
    let too_big =
        |n: u64| nano_core::NanoError::Integrity(format!("{}: {n} bytes exceeds the {max}-byte limit", path.display()));
    if len > max {
        return Err(too_big(len));
    }
    let mut text = String::with_capacity(len as usize);
    file.take(max + 1)
        .read_to_string(&mut text)
        .map_err(|e| nano_core::NanoError::Integrity(format!("{}: {e}", path.display())))?;
    if text.len() as u64 > max {
        return Err(too_big(text.len() as u64));
    }
    Ok(text)
}

/// Read exactly `buf.len()` bytes at `offset`.
pub fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, offset)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0usize;
        while done < buf.len() {
            let n = file.seek_read(&mut buf[done..], offset + done as u64)?;
            if n == 0 {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "short positioned read"));
            }
            done += n;
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        compile_error!("nano-tensor needs positioned reads (unix or windows)");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capped_reads_refuse_big_files() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("config.json");
        std::fs::write(&p, "x".repeat(100)).unwrap();
        assert_eq!(read_to_string_capped(&p, 100).unwrap().len(), 100);
        let e = read_to_string_capped(&p, 99).unwrap_err();
        assert_eq!(e.code(), "integrity_failed", "{e}");
    }
}
