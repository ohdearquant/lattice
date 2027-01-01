#!/usr/bin/env python3
"""Hold the machine-wide bench locks for the duration of a command.

    bench-locks.py --label <label> --status-file <path> -- <cmd> [args...]

Acquires BOTH machine-wide advisory locks, runs <cmd> while holding them, and
releases them when <cmd> exits. Exit status is <cmd>'s, except when a lock
cannot be acquired, which exits 75 without running anything.

UNCONDITIONAL, AND THAT IS THE POINT. Neither lock is conditional on detecting
CI, and neither is conditional on classifying the selected bench target as
GPU-driving. A classifier is where the fail-open would live: it would have to
recognize a bench name nobody has seen yet, a feature combination nobody
enumerated, and a transitive dependency that pulls Metal in without announcing
itself in the target name. Every miss passes the check while the GPU spins.
Taking both locks always deletes the classifier, and there is then nothing left
to get wrong. The cost is that a CPU-only bench serializes against GPU work,
which is correct rather than merely tolerable: GPU work running during a CPU
bench IS ambient load, and excluding the largest controllable consumer on the
machine costs nothing on an uncontended box.

The same reasoning covers taking the Metal GPU lock on a platform that has no
Metal. An uncontended flock costs microseconds, and a platform test here would
be one more absence-based conditional in a guard whose whole purpose is to stop
being conditional.

flock(1) IS NOT USED, because it does not exist on macOS (it is util-linux) and
every local run of this script happens there. A shell lock written from Linux
habit ships something that is silently absent on the machine that matters, and
command-not-found inside a backgrounded leg is invisible. This uses fcntl.flock
directly, which is what the fleet bench-window helper already does.

THE LOCK FDS ARE NOT INHERITED by default (subprocess's close_fds default). A
leaked lock fd in a long-lived build daemon holds the window open machine-wide
long after the run that took it, because a flock is released only when every
descriptor referring to that open file description is closed.

``--pass-lock-fds`` is the narrow exception for dedicated wrapper processes.
The immediate supervisor verifies the descriptors and keeps them private while
running descriptor-free measurement children. ``bench_supervision.py`` gives
cooperating entry points a separate handoff pipe, never an open file description
that can release either advisory lock. The bench-compare route uses that same
supervisor boundary, so arbitrary commands and build descendants on these
ordinary wrapper routes never receive the capabilities. Explicit GPU admission
adds one narrow exception: the verified supervisor itself launches a selected
benchmark with the GPU descriptor as stdin. Cargo, build scripts, the ABBA body,
and ordinary embed commands remain descriptor-free. The original descriptors
stay here through command completion and process-group cleanup.

WHY lsof IS ONLY A DIAGNOSTIC HERE. lsof lists processes that have the lock
file OPEN, which is a superset of those holding a flock on it, and it does not
distinguish an exclusive hold from a shared one. That is enough to tell a
waiting operator who to look at, and it is NOT enough to conclude "a parent
already holds this, so I can skip acquiring". Nothing in this file draws that
conclusion; if lsof is unavailable the wait is simply less informative, never
shorter.
"""

from __future__ import annotations

import argparse
import fcntl
import os
import signal
import shutil
import subprocess
import sys
import time

BENCH_WINDOW = "/tmp/lion-bench-window.lock"
GPU_LOCK = "/tmp/lion-metal-gpu-test.lock"

# How old a lock file may be when the system refuses to refresh its times.
UNREFRESHED_LIMIT_S = 24 * 60 * 60

# Matches the fleet bench-window helper (1800s) and the in-repo GPU test lock
# (30 minutes). A bench that has waited half an hour is not queued behind a
# peer, it is behind something wedged, and the operator needs to be told rather
# than kept waiting.
TIMEOUT_S = 1800

# The fleet pending-marker protocol: a marker named by the acquiring PID is
# dropped BEFORE the blocking acquire starts and removed on exit, so it covers
# both "waiting" and "running". Shared-side consumers poll this directory
# instead of probing the lock, because a non-blocking probe cannot tell an
# exclusive bench apart from an unrelated shared holder.
PENDING_DIR = "/tmp/lion-bench-window-pending"

LOCK_EXIT = 75
REFUSAL_EXIT = 2

# Read by lattice_metal_runtime::measurement::gpu_test_lock_for_path (Rust side:
# crates/metal-runtime/src/measurement.rs). Set on any launch route below where
# this process retains GPU_LOCK and does not hand it to the child: a target
# that calls gpu_test_lock() itself would otherwise wait out its own 30-minute
# timeout against a lock this process is holding (#1643). The --pass-lock-fds
# route below hands the descriptors themselves to its immediate child instead,
# so it does not set this.
SUPERVISOR_MARKER_ENV = "LATTICE_GPU_LOCK_SUPERVISOR_PID"


def _log(msg: str) -> None:
    sys.stderr.write(f"[bench-locks] {msg}\n")
    sys.stderr.flush()


def ancestors() -> list[int]:
    """This process's ancestor PIDs, nearest first."""
    chain: list[int] = []
    pid = os.getppid()
    seen: set[int] = set()
    while pid > 1 and pid not in seen:
        seen.add(pid)
        chain.append(pid)
        try:
            out = subprocess.run(
                ["ps", "-o", "ppid=", "-p", str(pid)],
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout.strip()
            pid = int(out) if out else 0
        except (subprocess.SubprocessError, OSError, ValueError):
            # OSError covers ps being absent or process inspection being denied.
            # SubprocessError is not a subclass of it, so both are needed: this
            # runs while a lock is contended, and a traceback here would replace
            # the contention diagnostic with a crash.
            break
    return chain


def _openers(path: str) -> list[tuple[int, str]]:
    """(pid, executable name) for processes with `path` open. Diagnostic only.

    THE EXECUTABLE NAME, NEVER THE COMMAND LINE. `ps -o command=` would be more
    informative and is the wrong trade: arguments carry tokens, keys and
    connection strings, and this message is written to stderr by a script that
    runs in this repository's workflows, whose job logs are publicly readable.
    A diagnostic that can disclose a credential is not worth the extra context;
    a PID plus a name is enough for an operator to run `ps` themselves on the
    machine where doing so is safe.
    """
    if shutil.which("lsof") is None:
        return []
    try:
        out = subprocess.run(
            ["lsof", "-t", path], capture_output=True, text=True, timeout=10
        ).stdout.split()
    except (subprocess.SubprocessError, OSError):
        return []
    found = []
    for tok in out:
        try:
            pid = int(tok)
        except ValueError:
            continue
        try:
            name = subprocess.run(
                ["ps", "-o", "comm=", "-p", str(pid)],
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout.strip()
        except (subprocess.SubprocessError, OSError):
            name = "?"
        found.append((pid, os.path.basename(name)[:64] or "?"))
    return found


def _describe_contention(path: str) -> str:
    openers = _openers(path)
    if not openers:
        return f"holder unknown (lsof {path} reported nothing)"
    mine = set(ancestors())
    parts = []
    for pid, cmd in openers:
        tag = " <- AN ANCESTOR OF THIS RUN" if pid in mine else ""
        parts.append(f"pid {pid}{tag}: {cmd}")
    return "; ".join(parts)


def _refresh(fd: int) -> None:
    """Keep the lock file recent, so that a cleaner of old files leaves it alone.

    Another user's file can be locked here, but the system may refuse to set its
    times. Runs of its owner keep it recent, so a refusal is accepted while the
    file is younger than a day. macOS removes a file from /tmp after three days
    without use, and a run that lost its lock file would exclude nobody. An older
    file is therefore refused. bench_supervision.py has the same rule.
    """
    try:
        os.utime(fd, None)
    except PermissionError:
        if time.time() - os.fstat(fd).st_mtime > UNREFRESHED_LIMIT_S:
            raise


def acquire(path: str, name: str) -> tuple[int, str]:
    """Take an exclusive flock on `path`, waiting up to TIMEOUT_S.

    Returns (fd, disposition). Exits LOCK_EXIT rather than returning on
    timeout: a bench that could not be isolated must not run, because a number
    produced under unknown conditions is indistinguishable from one produced
    under good conditions and the reader will assume the good case.
    """
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
    try:
        # Keep the open inode recent while waiting for the existing lock holder.
        _refresh(fd)
    except OSError:
        os.close(fd)
        raise
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fd, "acquired immediately (uncontended)"
    except OSError:
        pass

    # Contended. Say so at once and name who to look at: a script that goes
    # silent for up to half an hour reads as a hang, and an operator who cannot
    # see why cannot decide whether to wait or interrupt.
    _log(f"waiting for the {name} lock at {path}")
    _log(f"  currently open by: {_describe_contention(path)}")
    _log(
        "  if one of those is an ancestor of this run, a caller-side bench-window "
        "wrapper is the likely cause: this script now takes both locks itself and "
        "must not be wrapped."
    )
    started = time.time()
    deadline = started + TIMEOUT_S
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            waited = time.time() - started
            return fd, f"acquired after waiting {waited:.0f}s"
        except OSError:
            if time.time() >= deadline:
                _log(f"FATAL: no exclusive {name} lock within {TIMEOUT_S}s.")
                _log(f"  open by: {_describe_contention(path)}")
                _log(f"  inspect with: lsof {path}")
                sys.exit(LOCK_EXIT)
            time.sleep(2)


def _terminate_process_group(pgid: int) -> bool:
    """Keep the lock window closed until no in-group measurement can run."""

    found_group = False
    while True:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            return found_group
        except PermissionError:
            # A zombie-only group can report EPERM until its new parent reaps it.
            found_group = True
        else:
            found_group = True
        time.sleep(0.01)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument(
        "--status-file",
        required=True,
        help="where to record this supervisor's PID and lock dispositions",
    )
    ap.add_argument(
        "--pass-lock-fds",
        action="store_true",
        help="pass both acquired lock descriptors to the immediate command",
    )
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args()

    cmd = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd
    if not cmd:
        ap.error("no command given after --")

    marker = os.path.join(PENDING_DIR, str(os.getpid()))
    dispositions: list[str] = []
    fds: list[int] = []
    try:
        try:
            os.makedirs(PENDING_DIR, exist_ok=True)
            with open(marker, "w") as fh:
                fh.write(args.label + "\n")

            for path, name in (
                (BENCH_WINDOW, "bench-window"),
                (GPU_LOCK, "Metal GPU"),
            ):
                fd, how = acquire(path, name)
                fds.append(fd)
                dispositions.append(f"{name} ({path}): {how}")

            os.makedirs(
                os.path.dirname(os.path.abspath(args.status_file)), exist_ok=True
            )
            with open(args.status_file, "w") as fh:
                fh.write(f"supervisor_pid={os.getpid()}\n")
                for line in dispositions:
                    fh.write(f"lock={line}\n")
        except OSError as exc:
            _log(f"cannot prepare bench-lock setup: {exc}; refusing to measure")
            return REFUSAL_EXIT

        if args.pass_lock_fds:
            child_env = os.environ.copy()
            child_env["LATTICE_BENCH_LOCK_FDS"] = ",".join(str(fd) for fd in fds)
            proc = subprocess.Popen(
                cmd,
                env=child_env,
                pass_fds=tuple(fds),
                start_new_session=True,
            )
            try:
                returncode = proc.wait()
            except BaseException:
                _terminate_process_group(proc.pid)
                raise
            live_descendants = _terminate_process_group(proc.pid)
            if returncode == 0 and live_descendants:
                _log(
                    "measurement command exited with live process-group descendants; "
                    "terminated them before releasing locks"
                )
                return REFUSAL_EXIT
            return returncode

        # close_fds defaults True, so neither lock fd reaches cmd or anything
        # cmd spawns. Both stay held here for cmd's whole lifetime. cmd is not
        # handed the lock, so it must be told who holds it (see
        # SUPERVISOR_MARKER_ENV above) rather than inherit an environment that
        # says nothing about GPU_LOCK's holder.
        plain_env = os.environ.copy()
        plain_env[SUPERVISOR_MARKER_ENV] = str(os.getpid())
        return subprocess.call(cmd, env=plain_env)
    finally:
        try:
            os.unlink(marker)
        except OSError:
            pass
        for fd in fds:
            try:
                os.close(fd)
            except OSError:
                pass


if __name__ == "__main__":
    sys.exit(main())
