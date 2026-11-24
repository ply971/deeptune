"""scripts/make_submission.py packs the committed code without large media or agent files."""
import importlib.util
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None
    or subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True).returncode != 0,
    reason="needs git and a checkout with history",
)


def _load():
    spec = importlib.util.spec_from_file_location("make_submission", ROOT / "scripts" / "make_submission.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _names(path):
    with zipfile.ZipFile(path) as z:
        return [i.filename for i in z.infolist() if not i.is_dir()]


def test_zip_has_code_and_skips_media(tmp_path):
    ms = _load()
    out = ms.build(tmp_path / "sub.zip")
    names = _names(out)
    tracked = subprocess.run(["git", "-C", str(ROOT), "ls-files"], capture_output=True, text=True,
                             check=True).stdout.splitlines()

    assert "deeptune/deeptune.py" in names
    assert "deeptune/README.md" in names
    assert any(n.startswith("deeptune/tests/") for n in names)
    assert not any(n.endswith(".mp4") and n.startswith("deeptune/docs/source/_static/") for n in names)
    assert not any(n.startswith("deeptune/analyse-video/") for n in names)
    assert not any(n.startswith("deeptune/.claude/") for n in names)
    # nothing beyond what git tracks
    assert {n[len("deeptune/"):] for n in names} <= set(tracked)
    # every tracked .py file outside the excluded folders is packed
    py = {f for f in tracked if f.endswith(".py") and not f.startswith((".claude/", "analyse-video/"))}
    assert py <= {n[len("deeptune/"):] for n in names}


def test_report_is_added(tmp_path):
    ms = _load()
    rep = tmp_path / "REPORT.pdf"
    rep.write_bytes(b"%PDF-1.4 test")
    names = _names(ms.build(tmp_path / "sub.zip", report=rep))
    assert "deeptune/REPORT.pdf" in names


def test_missing_report_is_refused(tmp_path):
    ms = _load()
    with pytest.raises(FileNotFoundError):
        ms.build(tmp_path / "sub.zip", report=tmp_path / "nope.pdf")
