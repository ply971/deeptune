# How to run (CSCI 555 submission)

This is DeepTune with the video analysis platform and desktop app built for the
CSCI 555 term project. Datasets, model weights and experiment outputs are not in
the zip: they are large, and pretrained weights download on first use.

## Install (Windows, Python 3.12)

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[test]"
```

The default Windows `torch` wheel runs on the CPU. For an NVIDIA GPU, install the
CUDA build of the same versions:

```powershell
.venv\Scripts\python.exe -m pip install "torch==2.14.0+cu130" "torchvision==0.29.0+cu130" --index-url https://download.pytorch.org/whl/cu130
```

On Linux or macOS use `.venv/bin/python` in place of `.venv\Scripts\python.exe`.

## Run the desktop app

```powershell
.venv\Scripts\python.exe desktop\app.py
```

Every command-line option is also in the app. The **Analyse Video** page opens a
trained model and a video to track, count, segment, ask questions, search, find
chapters and explain a prediction.

## Run the tests

```powershell
.venv\Scripts\python.exe -m pytest tests -q
```

They run on the CPU in about 25 minutes, with tiny synthetic clips and no downloads.
`scripts\check.ps1` (`scripts/check.sh` on Linux) runs `pip check`, the tests and two
short video smoke runs, and prints one `CHECK PASS|FAIL` line.

## Train a video model from the command line

```powershell
.venv\Scripts\python.exe deeptune.py --help
.venv\Scripts\python.exe scripts\smoke_video.py --model r3d_18
```

`README.md` has a section for each feature with its commands. `docs/video-plan/PLAN.md`
is the project plan, and `docs/video-plan/PROGRESS.md` logs what was done, the test
counts and the measured results, newest first.
