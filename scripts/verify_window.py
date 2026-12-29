#!/usr/bin/env python3
"""Verify a window against the exact input bytes. Never execute a supplied proof."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
LIMIT = 16 * 1024 * 1024


def run(*args):
    return subprocess.run(args, cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True)


def report(status, **fields):
    print(json.dumps({"valid": status == 0, **fields}, separators=(",", ":")))
    return status


def snapshot(source, target):
    with source.open("rb") as f:
        data = f.read(LIMIT + 1)
    if len(data) > LIMIT:
        raise ValueError("record exceeds 16 MiB")
    target.write_bytes(data)
    return target


def verify(args, directory):
    mode, theorem = [], "Replay.equivalent"
    if args.measured:
        mode, theorem = ["--measured"], "MeasuredReplay.measured"
    if args.sft:
        mode = ["--sft", snapshot(args.sft, directory / "SFT.json")]
        theorem = "JoinedReplay.endToEnd"
    window = snapshot(args.window, directory / "Window.json")
    build = run("lake", "--wfail", "build", "window")
    if build.returncode:
        sys.stderr.buffer.write(build.stdout + build.stderr)
        return report(2, error="build_failed")
    emitted = run(ROOT / ".lake/build/bin/window", "--emit-lean", *mode, window)
    if emitted.returncode:
        sys.stdout.buffer.write(emitted.stderr)
        return emitted.returncode if emitted.returncode in (1, 2) else 2
    if args.certificate:
        # Only the bytes emitted by this checkout reach Lean. No imports,
        # commands or comments from an external proof are evaluated.
        with args.certificate.open("rb") as f:
            if f.read(len(emitted.stdout) + 1) != emitted.stdout:
                return report(1, error="certificate_mismatch")
    fresh = directory / "FreshReplay.lean"
    fresh.write_bytes(emitted.stdout)
    checked = run("lake", "env", "lean", "-DwarningAsError=true", fresh)
    if checked.returncode or theorem.encode() not in checked.stdout:
        sys.stderr.buffer.write(checked.stdout + checked.stderr)
        return report(2, error="kernel_replay_failed")
    return report(0, theorem=theorem, certificate_matched=args.certificate is not None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--measured", action="store_true")
    mode.add_argument("--sft", type=Path, metavar="BATCH.json")
    parser.add_argument("--certificate", type=Path, metavar="REPLAY.lean")
    parser.add_argument("window", type=Path)
    args = parser.parse_args()
    try:
        with TemporaryDirectory() as tmp:
            return verify(args, Path(tmp).resolve())
    except (OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return report(2, error="input_or_io")


if __name__ == "__main__":
    sys.exit(main())
