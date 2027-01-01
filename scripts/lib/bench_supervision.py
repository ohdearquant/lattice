#!/usr/bin/env python3
"""Run a local measurement through the repository's cooperative supervisor.

Measurement entry points call :func:`ensure_python_entrypoint` before doing
work. Shell and Node entry points invoke the ``run``/``verify`` CLI below.
On the ordinary wrapper route, ``bench-locks.py`` retains the lock descriptors
while an entry point receives only a liveness pipe; measurement code never
receives a descriptor capable of releasing the locks. Explicit GPU admission
uses a private planned launcher: only its selected benchmark receives the GPU
descriptor, and the original owner retains its copies through group cleanup.
The ordinary handoff samples
caller-supplied state and does not authenticate a deliberate same-user caller.
"""

from __future__ import annotations

import sys

# 3.10 covers this module's own zip(..., strict=True) (PEP 618), but the
# measurement scripts this supervisor hands off to (scripts/perf-bench-gate.py,
# scripts/lib/machine-state-probe.py) already require 3.11 (`datetime.UTC`,
# PEP 604 checked at their own entry). Floor here at the graph's actual
# requirement so a 3.10 interpreter fails fast at this entry point instead of
# passing here and crashing two steps later inside the measurement body.
_MIN_PYTHON = (3, 11)
if sys.version_info < _MIN_PYTHON:
    sys.stderr.write(
        "bench-supervision: requires Python >= "
        f"{'.'.join(str(part) for part in _MIN_PYTHON)} "
        "(this harness and the measurement scripts it hands off to use "
        "zip(..., strict=True) and datetime.UTC); found "
        f"{sys.version.split()[0]} at {sys.executable}. "
        "Install a newer interpreter (e.g. `brew install python@3.12`) and "
        "point the caller at it explicitly rather than relying on PATH.\n"
    )
    sys.exit(1)

import argparse
import fcntl
import json
import os
import re
import runpy
import select
import stat
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LOCKS = REPO / "scripts" / "lib" / "bench-locks.py"
QUIET_PROBE = REPO / "scripts" / "lib" / "quiet-probe.py"
# How old a lock file may be when the system refuses to refresh its times.
UNREFRESHED_LIMIT_S = 24 * 60 * 60
STATUS_ENV = "LATTICE_BENCH_LOCK_STATUS"
FDS_ENV = "LATTICE_BENCH_LOCK_FDS"
SUPERVISOR_FD_ENV = "LATTICE_BENCH_SUPERVISOR_FD"
QUIET_ENV = "LATTICE_BENCH_QUIET_SUPERVISION"
TARGET_PROTECTION_ENV = "LATTICE_BENCH_CARGO_TARGET_PROTECTION"
# Same name as bench-locks.py's own constant (#1643): once this process has
# verified the inherited descriptors below, it is the one holding GPU_LOCK,
# so its own non-handoff launch of `command` must name itself, not
# bench-locks.py's now-waiting pid, as the marker.
SUPERVISOR_MARKER_ENV = "LATTICE_GPU_LOCK_SUPERVISOR_PID"
REFUSAL_EXIT = 2


class SupervisionError(RuntimeError):
    """The cooperative benchmark supervision contract was not observed."""


def _canonical_lock_paths() -> tuple[Path, Path]:
    config = runpy.run_path(str(LOCKS))
    try:
        paths = (Path(config["BENCH_WINDOW"]), Path(config["GPU_LOCK"]))
    except (KeyError, TypeError) as exc:
        raise SupervisionError("bench-locks.py has no canonical lock paths") from exc
    return paths


def _lock_paths(lock_lines: list[str]) -> list[Path]:
    paths: list[Path] = []
    for line in lock_lines:
        match = re.search(r"\((/[^)]*)\):", line)
        if match is None:
            raise SupervisionError(f"lock receipt line has no absolute path: {line!r}")
        paths.append(Path(match.group(1)))
    return paths


def _validated_receipt_paths(lock_lines: list[str]) -> tuple[Path, Path]:
    receipt_paths = _lock_paths(lock_lines)
    canonical_paths = _canonical_lock_paths()
    for receipt_path, canonical_path in zip(
        receipt_paths, canonical_paths, strict=True
    ):
        if receipt_path != canonical_path:
            raise SupervisionError(
                f"lock receipt names {receipt_path}; expected {canonical_path}"
            )
    return canonical_paths


def _sample_path_identities(
    fds: tuple[int, int], paths: tuple[Path, Path], *, phase: str
) -> None:
    """Detect a pathname mismatch at one instant for cooperative callers."""

    inode_pairs: list[tuple[int, int]] = []
    for fd, path in zip(fds, paths, strict=True):
        try:
            fd_stat = os.fstat(fd)
            path_stat = path.stat()
        except (OSError, OverflowError) as exc:
            raise SupervisionError(
                f"held lock descriptor {fd} cannot be matched to {path} {phase}: {exc}"
            ) from exc
        fd_pair = (fd_stat.st_dev, fd_stat.st_ino)
        path_pair = (path_stat.st_dev, path_stat.st_ino)
        if fd_pair != path_pair:
            raise SupervisionError(f"canonical lock {path} changed {phase}")
        inode_pairs.append(fd_pair)
    if len(set(inode_pairs)) != 2:
        raise SupervisionError("canonical benchmark locks must use distinct inodes")


def _refresh(fd: int) -> None:
    """Keep a lock file recent. A refusal is accepted while the file is younger than a day.

    The reason is in bench-locks.py, which has the same rule.
    """
    try:
        os.utime(fd, None)
    except PermissionError:
        if time.time() - os.fstat(fd).st_mtime > UNREFRESHED_LIMIT_S:
            raise


def _verify_inherited_fds(paths: tuple[Path, Path]) -> tuple[int, int]:
    raw = os.environ[FDS_ENV]
    try:
        fds = tuple(int(value) for value in raw.split(","))
    except ValueError as exc:
        raise SupervisionError(f"{FDS_ENV} contains a non-integer descriptor") from exc
    if len(fds) != 2 or len(set(fds)) != 2:
        raise SupervisionError(f"{FDS_ENV} must name exactly two descriptors")

    _sample_path_identities(fds, paths, phase="before acquisition")
    for fd, path in zip(fds, paths, strict=True):
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            _refresh(fd)
            os.set_inheritable(fd, False)
        except OSError as exc:
            raise SupervisionError(
                f"could not acquire canonical lock {path} on descriptor {fd}: {exc}"
            ) from exc
    # This sample detects a replacement that remains present at this instant.
    # Advisory flock cannot prevent rename-and-restore by a hostile same-user
    # caller, so this is a cooperative-caller diagnostic, not continuous proof.
    _sample_path_identities(fds, paths, phase="while acquiring locks")
    return fds[0], fds[1]


def _read_receipt() -> tuple[Path, list[str]]:
    raw_path = os.environ.get(STATUS_ENV)
    if not raw_path:
        raise SupervisionError(f"{STATUS_ENV} is not set")
    status = Path(raw_path)
    try:
        lines = status.read_text().splitlines()
    except OSError as exc:
        raise SupervisionError(f"cannot read lock receipt {status}: {exc}") from exc

    pid_lines = [line for line in lines if line.startswith("supervisor_pid=")]
    if len(pid_lines) != 1:
        raise SupervisionError(
            f"lock receipt {status} must contain exactly one supervisor_pid"
        )
    try:
        int(pid_lines[0].split("=", 1)[1])
    except ValueError as exc:
        raise SupervisionError(
            f"lock receipt {status} has an invalid supervisor PID"
        ) from exc

    lock_lines = [line for line in lines if line.startswith("lock=")]
    if len(lock_lines) != 2:
        raise SupervisionError(
            f"lock receipt {status} must contain both machine-wide locks"
        )
    return status, lock_lines


def verify_supervision() -> tuple[Path, tuple[int, int], tuple[Path, Path]]:
    """Acquire inherited lock descriptors inside the wrapper process or raise."""

    status, lock_lines = _read_receipt()
    if FDS_ENV not in os.environ:
        raise SupervisionError(f"{FDS_ENV} is not set")
    paths = _validated_receipt_paths(lock_lines)
    return status, _verify_inherited_fds(paths), paths


def _sample_open_pipe_writer() -> int:
    raw = os.environ.get(SUPERVISOR_FD_ENV)
    if raw is None:
        raise SupervisionError(f"{SUPERVISOR_FD_ENV} is not set")
    try:
        fd = int(raw)
        fd_stat = os.fstat(fd)
        if not stat.S_ISFIFO(fd_stat.st_mode):
            raise SupervisionError(
                f"{SUPERVISOR_FD_ENV} does not name a supervision pipe"
            )
        readable, _, _ = select.select([fd], [], [], 0)
    except SupervisionError:
        raise
    except (OSError, OverflowError, ValueError) as exc:
        raise SupervisionError(
            f"{SUPERVISOR_FD_ENV} does not name a live supervision pipe: {exc}"
        ) from exc
    if readable:
        raise SupervisionError(
            "supervision pipe had data or no open writer at the handoff sample"
        )
    return fd


def _sample_locks_are_contended(paths: tuple[Path, Path]) -> None:
    """Sample both names for contention, without attributing the holder."""

    for path in paths:
        try:
            fd = os.open(path, os.O_RDWR)
        except OSError as exc:
            raise SupervisionError(f"cannot open canonical lock {path}: {exc}") from exc
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                continue
            fcntl.flock(fd, fcntl.LOCK_UN)
            raise SupervisionError(
                f"canonical lock {path} is not contended at the handoff sample"
            )
        finally:
            os.close(fd)


def sample_measurement_handoff() -> tuple[Path, int, tuple[Path, Path]]:
    """Sample a cooperative handoff without receiving lock descriptors."""

    status, lock_lines = _read_receipt()
    paths = _validated_receipt_paths(lock_lines)
    # The ordinary wrapper creates this pipe after acquiring both descriptors.
    # A same-user caller can forge the receipt, pipe, and momentary contention,
    # so these samples catch accidental handoff misuse rather than authenticate
    # the holder or prove that contention continues through the measurement.
    pipe_fd = _sample_open_pipe_writer()
    _sample_locks_are_contended(paths)
    return status, pipe_fd, paths


def _slug(label: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", label).strip("-")
    return slug or "measurement"


def _status_path(label: str) -> Path:
    return REPO / ".cache" / "bench-supervision" / f"{_slug(label)}.status"


def _quiet(label: str) -> bool:
    result = subprocess.run(
        [sys.executable, str(QUIET_PROBE), "--label", label],
        check=False,
    )
    return result.returncode == 0


def _handoff_quiet(label: str, mode: str) -> tuple[bool, str]:
    """Sample admitted work inside its guard, with the caller's quiet contract."""
    commands = []
    if mode == "compare":
        if sys.platform == "darwin":
            commands.append(
                [
                    sys.executable,
                    str(REPO / "scripts" / "perf_governor.py"),
                    "--checkpoint",
                    "--label",
                    label,
                    "--cooldown",
                    "30",
                    "--afk-threshold",
                    "30",
                ]
            )
        else:
            commands.append(
                [
                    sys.executable,
                    str(REPO / "scripts" / "lib" / "machine-state-probe.py"),
                    "--label",
                    label,
                ]
            )
    commands.append([sys.executable, str(QUIET_PROBE), "--label", label])
    deadline = time.monotonic() + 100
    output: list[str] = []
    probe_env = os.environ.copy()
    for name in (
        FDS_ENV,
        SUPERVISOR_FD_ENV,
        "LATTICE_GPU_HANDOFF_FD",
        "LATTICE_GPU_HANDOFF_CONTROL",
        "LATTICE_GPU_HANDOFF_TOKEN",
        "LATTICE_GPU_HANDOFF_BROKER",
        "LATTICE_GPU_HANDOFF_BROKER_TOKEN",
    ):
        probe_env.pop(name, None)
    for command in commands:
        try:
            result = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                env=probe_env,
                timeout=max(0.01, deadline - time.monotonic()),
            )
        except (OSError, subprocess.SubprocessError) as exc:
            output.append(f"{label}: quiet checkpoint failed: {exc}\n")
            return False, "".join(output)
        output.extend((result.stdout, result.stderr))
        if result.returncode != 0 or not result.stdout.strip():
            output.append(f"{label}: quiet checkpoint failed or produced no record\n")
            return False, "".join(output)
    return True, "".join(output)


def _cargo_target_directory(command: list[str]) -> Path:
    metadata_args: list[str] = []
    cargo = "cargo"
    toolchain: list[str] = []
    target_arg: str | None = None
    if command and Path(command[0]).name == "cargo":
        cargo = command[0]
        remaining = command[1:]
        if remaining and remaining[0].startswith("+"):
            toolchain = [remaining[0]]
            remaining = remaining[1:]
        args = iter(remaining)
        for arg in args:
            if arg == "--":
                break
            if arg in ("--target-dir", "--manifest-path", "--config"):
                value = next(args, None)
                if not value:
                    raise SupervisionError(f"{arg} has no value")
                if arg == "--target-dir":
                    target_arg = value
                else:
                    metadata_args.extend((arg, value))
            elif arg.startswith("--target-dir="):
                target_arg = arg.split("=", 1)[1]
            elif arg.startswith(("--manifest-path=", "--config=")):
                metadata_args.append(arg)
    if target_arg is not None:
        if not target_arg:
            raise SupervisionError("--target-dir has no value")
        return Path(target_arg).resolve()
    if (
        "CARGO_TARGET_DIR" in os.environ
        and "CARGO_BUILD_TARGET_DIR" not in os.environ
        and not any(arg == "--config" or arg.startswith("--config=") for arg in metadata_args)
    ):
        value = os.environ["CARGO_TARGET_DIR"]
        if not value:
            raise SupervisionError("CARGO_TARGET_DIR is empty")
        return Path(value).resolve()

    try:
        result = subprocess.run(
            [cargo, *toolchain, "metadata", "--format-version", "1", "--no-deps",
             "--locked", "--offline", *metadata_args],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise SupervisionError(f"cannot resolve Cargo target directory: {exc}") from exc
    if result.returncode != 0:
        reason = result.stderr.strip() or f"cargo metadata exited {result.returncode}"
        raise SupervisionError(f"cannot resolve Cargo target directory: {reason}")
    try:
        value = json.loads(result.stdout)["target_directory"]
        if not isinstance(value, str) or not value or not Path(value).is_absolute():
            raise ValueError("target_directory must be a nonempty absolute path")
        return Path(value).resolve()
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise SupervisionError(f"invalid Cargo target directory metadata: {exc}") from exc


def _protect_build_tree(tree: Path) -> bool:
    try:
        guard = subprocess.run(
            ["/bin/bash", str(REPO / "scripts/lib/ensure-noindex-marker.sh"), str(tree)],
            check=False,
        )
    except OSError as exc:
        print(
            f"bench-supervision: cannot protect {tree}: {exc}; refusing to measure",
            file=sys.stderr,
        )
        return False
    return guard.returncode == 0


def run_supervised(
    label: str,
    command: list[str],
    *,
    quiet: bool,
    entrypoint: bool = False,
    gpu_handoff: str | None = None,
) -> int:
    """Acquire both locks if needed, then run ``command`` under their receipt."""

    if not command:
        raise SupervisionError("no measurement command supplied")

    try:
        trees = ((REPO / "target").resolve(), (REPO / ".cache").resolve())
    except (OSError, RuntimeError) as exc:
        print(
            f"bench-supervision: cannot resolve build trees: {exc}; refusing to measure",
            file=sys.stderr,
        )
        return REFUSAL_EXIT
    for tree in trees:
        if not _protect_build_tree(tree):
            return REFUSAL_EXIT

    if STATUS_ENV not in os.environ:
        status = _status_path(label)
        try:
            status.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            print(
                f"bench-supervision: cannot create {status.parent}: {exc}; "
                "refusing to measure",
                file=sys.stderr,
            )
            return REFUSAL_EXIT
        env = os.environ.copy()
        if gpu_handoff is not None:
            try:
                from bench_admission import plan_command, plan_compare
                from bench_handoff import PLAN_DIGEST_ENV, PLAN_ENV, write_frozen_plan

                if PLAN_ENV in env or PLAN_DIGEST_ENV in env:
                    raise SupervisionError("stale GPU admission plan before preflight")
                if gpu_handoff == "compare":
                    plan = plan_compare(REPO, command[1:], env)
                elif gpu_handoff == "command":
                    plan = plan_command(REPO, command, env)
                else:
                    raise SupervisionError("unknown GPU admission mode")
                frozen_path, digest = write_frozen_plan(REPO, plan)
                env[PLAN_ENV] = str(frozen_path)
                env[PLAN_DIGEST_ENV] = digest
                command = plan["command"]
            except Exception as exc:
                raise SupervisionError(f"GPU admission preflight failed: {exc}") from exc
        env[STATUS_ENV] = str(status)
        if quiet:
            env[QUIET_ENV] = "1"
        else:
            env.pop(QUIET_ENV, None)
        argv = [
            sys.executable,
            str(LOCKS),
            "--label",
            label,
            "--status-file",
            str(status),
            "--pass-lock-fds",
            "--",
            sys.executable,
            str(Path(__file__).resolve()),
            "run",
            "--label",
            label,
        ]
        if quiet:
            argv.append("--quiet")
        if entrypoint:
            argv.append("--entrypoint")
        if gpu_handoff is not None:
            argv.extend(["--gpu-handoff", gpu_handoff])
        argv.extend(["--", *command])
        os.execvpe(sys.executable, argv, env)

    _, inherited_fds, paths = verify_supervision()
    try:
        target = _cargo_target_directory(command)
    except (SupervisionError, OSError, RuntimeError) as exc:
        target_protection = json.dumps({"status": "unresolved", "reason": str(exc)})
    else:
        if target not in trees and not _protect_build_tree(target):
            return REFUSAL_EXIT
        target_protection = json.dumps({"status": "marked", "directory": str(target)})
    print(
        f"[bench-supervision] Run conditions: cargo target protection {target_protection}",
        flush=True,
    )
    plan = None
    if gpu_handoff is not None:
        try:
            from bench_handoff import read_frozen_plan

            plan = read_frozen_plan(REPO, gpu_handoff, command)
        except Exception as exc:
            raise SupervisionError(f"GPU frozen admission failed: {exc}") from exc
    if quiet and not _quiet(f"{label}: before"):
        print(
            f"bench-supervision: machine was not quiet before {label}; "
            "refusing to measure",
            file=sys.stderr,
        )
        return REFUSAL_EXIT

    child_env = os.environ.copy()
    child_env[TARGET_PROTECTION_ENV] = target_protection
    child_env.pop(FDS_ENV, None)
    child_env.pop(SUPERVISOR_FD_ENV, None)
    if plan is not None:
        child_env.update(plan["environment"])
    if quiet:
        child_env[QUIET_ENV] = "1"

    handoff_pipe_fds: tuple[int, int] | None = None
    try:
        if entrypoint:
            read_fd, write_fd = os.pipe()
            handoff_pipe_fds = (read_fd, write_fd)
            child_env[SUPERVISOR_FD_ENV] = str(read_fd)
            pass_fds = (read_fd,)
        else:
            pass_fds = ()
        if plan is None:
            # This process (verified above via verify_supervision) holds
            # GPU_LOCK and does not hand it to `command`; a target under
            # `command` that calls gpu_test_lock() itself would otherwise
            # wait out its own 30-minute timeout against this pid (#1643).
            child_env[SUPERVISOR_MARKER_ENV] = str(os.getpid())
            result = subprocess.run(
                command,
                check=False,
                env=child_env,
                pass_fds=pass_fds,
            )
        else:
            try:
                from bench_handoff import HandoffService

                service = HandoffService(
                    plan,
                    inherited_fds[1],
                    lambda: _sample_path_identities(
                        inherited_fds, paths, phase="at the measured-phase handoff"
                    ),
                    _handoff_quiet,
                )
                result = subprocess.CompletedProcess(
                    command, service.run(command, child_env, pass_fds)
                )
            except Exception as exc:
                raise SupervisionError(f"GPU measurement handoff failed: {exc}") from exc
    finally:
        if handoff_pipe_fds is not None:
            for fd in handoff_pipe_fds:
                os.close(fd)
        if plan is not None:
            try:
                from bench_handoff import remove_frozen_plan

                remove_frozen_plan(REPO)
            except Exception as exc:
                raise SupervisionError(f"cannot remove GPU admission plan: {exc}") from exc

    # This endpoint sample catches a persistent pathname mismatch. The flock
    # contract is cooperative and does not claim rename-and-restore resistance.
    _sample_path_identities(inherited_fds, paths, phase="after measurement")
    if result.returncode != 0:
        return result.returncode

    if quiet and not _quiet(f"{label}: after"):
        print(
            f"bench-supervision: machine was not quiet after {label}; "
            "refusing to accept the result",
            file=sys.stderr,
        )
        return REFUSAL_EXIT
    return 0


def ensure_python_entrypoint(label: str, *, quiet: bool = False) -> None:
    """Re-exec this Python entry point under supervision when necessary."""

    if STATUS_ENV not in os.environ:
        command = [sys.executable, str(Path(sys.argv[0]).resolve()), *sys.argv[1:]]
        rc = run_supervised(label, command, quiet=quiet, entrypoint=True)
        raise SystemExit(rc)
    try:
        _, pipe_fd, _ = sample_measurement_handoff()
        os.environ.pop(SUPERVISOR_FD_ENV, None)
        os.close(pipe_fd)
    except SupervisionError as exc:
        print(f"bench-supervision: {exc}; refusing to measure", file=sys.stderr)
        raise SystemExit(REFUSAL_EXIT) from exc
    if quiet and os.environ.get(QUIET_ENV) != "1":
        print(
            f"bench-supervision: {label} requires ambient-idle gating, but its "
            "existing handoff is lock-only; refusing to measure",
            file=sys.stderr,
        )
        raise SystemExit(REFUSAL_EXIT)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    verify = sub.add_parser("verify")
    verify.add_argument("--require-quiet", action="store_true")
    verify.set_defaults(action="verify")

    run = sub.add_parser("run")
    run.add_argument("--label", required=True)
    run.add_argument("--quiet", action="store_true")
    run.add_argument("--gpu-handoff", choices=("compare", "command"))
    run.add_argument(
        "--entrypoint",
        action="store_true",
        help="pass a non-lock liveness pipe to a cooperating entrypoint",
    )
    run.add_argument("measurement", nargs=argparse.REMAINDER)
    run.set_defaults(action="run")

    args = parser.parse_args(argv)
    if args.action == "verify":
        try:
            if FDS_ENV in os.environ:
                verify_supervision()
            else:
                sample_measurement_handoff()
        except SupervisionError as exc:
            print(f"bench-supervision: {exc}; refusing to measure", file=sys.stderr)
            return REFUSAL_EXIT
        if args.require_quiet and os.environ.get(QUIET_ENV) != "1":
            print(
                "bench-supervision: this entrypoint requires ambient-idle "
                "gating, but its existing handoff is lock-only; refusing "
                "to measure",
                file=sys.stderr,
            )
            return REFUSAL_EXIT
        return 0

    measurement = args.measurement
    if measurement and measurement[0] == "--":
        measurement = measurement[1:]
    try:
        return run_supervised(
            args.label,
            measurement,
            quiet=args.quiet,
            entrypoint=args.entrypoint,
            gpu_handoff=args.gpu_handoff,
        )
    except SupervisionError as exc:
        print(f"bench-supervision: {exc}; refusing to measure", file=sys.stderr)
        return REFUSAL_EXIT


if __name__ == "__main__":
    sys.exit(main())
