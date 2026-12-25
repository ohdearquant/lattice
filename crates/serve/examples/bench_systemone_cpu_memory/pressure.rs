//! What the host reports, and a child process that takes its memory away.
//!
//! The child fills its pages with random words, so compressing them gains nothing, and reads every
//! page in a loop. It wires nothing. It exits when the kernel reports critical pressure, when it is
//! told to stop, and when the process that started it is gone.
use super::Result;
use std::fmt::Display;
use std::hint::black_box;
use std::io::{BufRead, BufReader, Read, stdin};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

pub(super) const HOLD_FLAG: &str = "--hold-gib";
const TRIED_GIB: [u64; 3] = [8, 10, 12];
/// The smallest of [`TRIED_GIB`] that kept every sample of a calibration run at the warn level on
/// the 16 GiB measurement host. `None` until that run is made.
const HELD_GIB: Option<u64> = None;
const PART_WORDS: usize = 8 << 20;
const PAGE_WORDS: usize = 2048;

/// The amounts one run holds, one after the other.
pub(super) fn amounts(mode: &str) -> Result<Vec<u64>> {
    match mode {
        "calibrate" => Ok(TRIED_GIB.to_vec()),
        "hold" => Ok(vec![HELD_GIB.ok_or("no calibrated amount to hold")?]),
        _ => Err("BENCH_PRESSURE must be calibrate or hold".into()),
    }
}

pub(super) struct Holder {
    child: Child,
    output: BufReader<ChildStdout>,
}

impl Holder {
    /// Start a child and wait until it holds `gib`, or give the reason it stopped first.
    // Waiting for the child would add its resident set to the figures of this process.
    #[allow(clippy::zombie_processes)]
    pub(super) fn start(gib: u64) -> Result<std::result::Result<Self, String>> {
        let mut child = Command::new(std::env::current_exe()?)
            .args([HOLD_FLAG, &gib.to_string()])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let output = child.stdout.take().ok_or("holder without an output")?;
        let mut holder = Self {
            child,
            output: BufReader::new(output),
        };
        let mut line = String::new();
        holder.output.read_line(&mut line)?;
        match line.trim() {
            "held" => Ok(Ok(holder)),
            "" => Err("the holder failed to start".into()),
            why => Ok(Err(why.to_owned())),
        }
    }

    /// Stop the child and give its pressure samples once its memory is free.
    pub(super) fn stop(mut self) -> Result<String> {
        drop(self.child.stdin.take());
        let mut text = String::new();
        self.output.read_to_string(&mut text)?;
        let text = text.trim();
        if text.is_empty() {
            return Err("the holder gave no samples".into());
        }
        Ok(text.to_owned())
    }
}

/// The child process.
pub(super) fn hold(gib: &str) -> Result<()> {
    let words = usize::try_from(gib.parse::<u64>()? << 27)?;
    let stop = Arc::new(AtomicBool::new(false));
    let told = Arc::clone(&stop);
    thread::spawn(move || {
        // Ends when the other end closes.
        let _ = stdin().read(&mut [0]);
        told.store(true, Ordering::Relaxed);
    });
    let mut samples = Samples::default();
    let mut held = Vec::new();
    held.try_reserve_exact(words)?;
    let mut word = 0x9e37_79b9_7f4a_7c15_u64;
    while held.len() < words {
        for _ in 0..PART_WORDS.min(words - held.len()) {
            word ^= word << 13;
            word ^= word >> 7;
            word ^= word << 17;
            held.push(word);
        }
        if samples.take()? || stop.load(Ordering::Relaxed) {
            println!("stopped=filling {samples}");
            return Ok(());
        }
    }
    println!("held");
    samples = Samples::default();
    loop {
        for part in held.chunks(PART_WORDS) {
            for page in part.chunks(PAGE_WORDS) {
                black_box(page[0]);
            }
            let critical = samples.take()?;
            if critical || stop.load(Ordering::Relaxed) {
                println!(
                    "stopped={} {samples}",
                    if critical { "critical" } else { "asked" }
                );
                return Ok(());
            }
        }
        thread::sleep(Duration::from_millis(50));
    }
}

/// The kernel's pressure level, at most four times a second.
#[derive(Default)]
struct Samples {
    last: Option<Instant>,
    normal: u32,
    warn: u32,
    critical: u32,
}

impl Samples {
    /// Whether the level is critical.
    fn take(&mut self) -> Result<bool> {
        let due = |last: Instant| last.elapsed() >= Duration::from_millis(250);
        if self.last.is_some_and(|last| !due(last)) {
            return Ok(false);
        }
        self.last = Some(Instant::now());
        match level()? {
            1 => self.normal += 1,
            2 => self.warn += 1,
            4 => self.critical += 1,
            other => return Err(format!("unknown memory pressure level {other}").into()),
        }
        Ok(self.critical != 0)
    }
}

impl Display for Samples {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self {
            normal,
            warn,
            critical,
            ..
        } = self;
        write!(f, "normal={normal} warn={warn} critical={critical}")
    }
}

#[cfg(target_os = "macos")]
fn level() -> Result<i32> {
    let mut level: libc::c_int = 0;
    let mut size = size_of_val(&level);
    // SAFETY: the name is a NUL-terminated literal, and `level` and `size` outlive the call, which
    // writes at most `size` bytes to `level`.
    let status = unsafe {
        libc::sysctlbyname(
            c"kern.memorystatus_vm_pressure_level".as_ptr(),
            (&raw mut level).cast(),
            &raw mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if status != 0 || size != size_of_val(&level) {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(level)
}

#[cfg(not(target_os = "macos"))]
fn level() -> Result<i32> {
    Err("the memory pressure level is read on macOS only".into())
}

/// Page faults of this process so far: those served from memory and those read from disk.
#[cfg(unix)]
pub(super) fn faults() -> Result<(i64, i64)> {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
    // SAFETY: `usage` is valid for a write of one `rusage`, and all-zero bytes are one.
    let usage = unsafe {
        if libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) != 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        usage.assume_init()
    };
    Ok((usage.ru_minflt, usage.ru_majflt))
}

#[cfg(not(unix))]
pub(super) fn faults() -> Result<(i64, i64)> {
    Err("page faults are read on Unix only".into())
}
