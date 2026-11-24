"""Build the CSCI 555 submission zip from a committed git revision.

The zip holds the code at ``--ref`` (default HEAD) as ``git archive`` sees it, minus
large media and files that are not part of the code:

* ``docs/source/_static/*.mp4``: the original DeepTune demo videos (about 23 MB)
* ``analyse-video/``: tracking outputs committed by mistake on 2026-10-31
* ``.claude/``: the coding-agent configuration and review board

``HOW_TO_RUN.md`` is part of the repository, so it is always inside. A report PDF can be
added at the zip root with ``--report``. Uncommitted changes are never included: the
script prints a warning when the working tree is dirty.

    python scripts/make_submission.py                      # .artifacts/submission/DeepTune-video-<date>.zip
    python scripts/make_submission.py --report REPORT.pdf --out D:/deeptune-submission.zip
"""
from __future__ import annotations

import argparse
import datetime as _dt
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXCLUDE = (
    "docs/source/_static/*.mp4",
    "analyse-video",
    ".claude",
)


def build(out: Path, ref: str = "HEAD", report: Path | None = None, prefix: str = "deeptune/") -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["git", "-C", str(ROOT), "archive", "--format=zip", f"--prefix={prefix}", "-o", str(out)]
    if report is not None:
        report = Path(report).resolve()
        if not report.is_file():
            raise FileNotFoundError(f"report not found: {report}")
        # --add-file puts the file under the prefix, next to the code
        cmd.append(f"--add-file={report}")
    cmd += [ref, "--", "."] + [f":(exclude){p}" for p in EXCLUDE]
    subprocess.run(cmd, check=True)
    return out


def summary(path: Path) -> tuple[int, int]:
    with zipfile.ZipFile(path) as z:
        files = [i for i in z.infolist() if not i.is_dir()]
    return len(files), path.stat().st_size


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path,
                    default=ROOT / ".artifacts" / "submission" / f"DeepTune-video-{_dt.date.today():%Y%m%d}.zip",
                    help="zip to write (default: .artifacts/submission/DeepTune-video-<date>.zip)")
    ap.add_argument("--ref", default="HEAD", help="git revision to pack (default: HEAD)")
    ap.add_argument("--report", type=Path, default=None, help="optional report file (e.g. REPORT.pdf) to add")
    args = ap.parse_args(argv)

    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True, check=True).stdout.strip()
    if dirty and args.ref == "HEAD":
        print("warning: uncommitted changes are NOT in the zip (it packs the last commit):", file=sys.stderr)
        print(dirty, file=sys.stderr)

    path = build(args.out, args.ref, args.report)
    n, size = summary(path)
    print(f"wrote {path}  ({n} files, {size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
