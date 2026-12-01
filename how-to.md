# How to transcribe the Chinese painting lectures

This is the setup and batch-transcription guide for this Mac. Translation (`trans-to-eng.py`) and subtitle / English-video work (`gen-sub.py`) are a separate step, covered next week.

Run the scripts from this repo: `~/Documents/vids`. On this machine `python3` is already the conda `pyscf` env (Python 3.11). If a new terminal does not have that, run `conda activate pyscf` first (`.zshrc` already tries to activate it).

## 1. Prerequisites

```bash
brew install ffmpeg whisper-cpp
# ffmpeg 7.x and whisper-cli at /usr/local/bin (Homebrew whisper.cpp).
# transcript.py looks up whisper-cli or whisper-cpp on PATH.

python3 -m pip install zhconv pypinyin
# zhconv: Chinese script normalize (without it, a warning is printed and that step is skipped)
# pypinyin: homophone fixes from the .md glossary (without it, those fixes are skipped, with a warning)
```

Whisper models live in `~/.cache/whisper-cpp`. `transcript.py --model` defaults to `base` and will download a missing model from Hugging Face on first use. This Mac already has `ggml-base.bin`, `ggml-tiny.bin`, and `ggml-large-v3-turbo.bin`.

Paraformer is recommended for these Chinese lectures, so you do not need Whisper for the batch below. Keep it installed as the fallback engine.

## 2. FunASR env (Paraformer / SenseVoice)

`transcript.py --asr paraformer` and `--asr sensevoice` run `funasr_asr.py` with the interpreter in `VIDS_ASR_PYTHON`, defaulting to `~/.venvs/asr/bin/python`. That env is a conda prefix (not a stock venv). Do not install torch/funasr into `pyscf`.

These are the commands that produced a working env on this Intel Mac (osx-64, CPU only). Two pitfalls are built into the order:

- `pip` cannot build `llvmlite` here (CMake cannot find LLVM), so `numba`, `llvmlite`, and `sentencepiece` come from conda-forge.
- A bare `pip install funasr` will upgrade NumPy to 2.x, which breaks `torch` 2.2.2. Pin NumPy to 1.26.4 after FunASR is installed.

```bash
# 1. Empty conda prefix with Python 3.11
conda create -y -p ~/.venvs/asr python=3.11

# 2. Binary builds pip cannot compile on this Mac; also pin NumPy < 2
conda install -y -p ~/.venvs/asr -c conda-forge numba llvmlite sentencepiece 'numpy<2'

# 3. CPU torch for Intel Mac, keep NumPy 1.x
~/.venvs/asr/bin/python -m pip install torch==2.2.2 torchaudio==2.2.2 'numpy==1.26.4'

# 4. FunASR (1.4.29 as of this setup) and zhconv
~/.venvs/asr/bin/python -m pip install funasr==1.4.29 zhconv

# 5. funasr may have pulled NumPy 2.x; pin it back
~/.venvs/asr/bin/python -m pip install 'numpy==1.26.4'
```

You do not need to `conda activate ~/.venvs/asr` for the lecture scripts. They call that Python directly. If the env is not at `~/.venvs/asr`, point at it:

```bash
export VIDS_ASR_PYTHON=/path/to/env/bin/python
```

Models download on the first Paraformer (or SenseVoice) run into `~/.cache/modelscope` (about 2.9 GB here): Paraformer-zh (FunASR selected the hotword-capable SeACo build), `fsmn-vad`, and `ct-punc`. Needs network once; later runs reuse the cache.

Quick check (expect `torch 2.2.2`, `numpy 1.26.4`, `funasr 1.4.29`):

```bash
~/.venvs/asr/bin/python -c "import torch, numpy, funasr, zhconv; print('torch', torch.__version__); print('numpy', numpy.__version__); print('funasr', funasr.__version__); print('zhconv ok')"
```

A `[transformers] Disabling PyTorch because PyTorch >= 2.6 is required but found 2.2.2` line is harmless. FunASR does not need that newer transformers/PyTorch stack.

## 3. Optional: Grok Voice Transcribe 2.0

Not needed for the Paraformer batch. Leave this until you have prepaid API credits.

- Put the key in `~/.env` only, as `XAI_API_KEY=...`, then `chmod 600 ~/.env`. Never put a `.env` in this repo or any other Dropbox-synced folder.
- `transcript.py` also looks for `.env` in the current directory and next to the script; those locations are unsafe here because `~/Documents/vids` is Dropbox-synced.
- X Premium / Premium+ / SuperGrok do **not** include API credits. Buy prepaid credits at [console.x.ai](https://console.x.ai).
- Default `--asr auto` uses Grok when `XAI_API_KEY` is set, otherwise Whisper. This machine already has a key in `~/.env`, so **always pass `--asr paraformer`** for the batch. Otherwise a run can hit Grok first (and fail without credits, or fall back to Whisper, which is many hours per lecture).

## 4. Running the batch

Lecture root (the default of `--dir` in `lecture-transcribe.py`):

```text
~/DropBox/VideoProj/ChinesePaintingLectures-Video
```

On this Mac, `DropBox` and `Dropbox` are the same folder. Override with `--dir` if needed.

Only a dated lesson folder with a strict production video is processed:

```text
<root>/YYYY-MM-DD <descriptive name>/YYYY-MM-DD <descriptive name>.mp4
```

Other mp4s in the folder (`videoNNNN.mp4`, shorter alternates, and so on) are ignored. Folders that do not start with a date (for example `_Calligraphy`) are skipped. A 0-byte or Dropbox online-only production file is skipped and reported — download it in Dropbox first if you want it transcribed.

For each production video, in folder-name (date) order:

1. If `{stem}.md` is missing, it is created (never overwritten) with the descriptive part of the folder name as a keyword:

   ```markdown
   Language: Simplified Chinese
   Topic: Chinese Painting 中国画
   common words: 笔，墨，书法，字，山水，花鸟，笔墨，用笔
   Keywords: 鸢尾鸭子
   ```

   You can add more keywords, or an optional `Accent:` / `口音:` line (for example `Southern Chinese` or `zh/z, ch/c, sh/s, -n/-ng`), before or after the first run.

2. If `{stem}_trans.txt` already exists, the folder is skipped unless you pass `--force`.
3. Otherwise `transcript.py` is run and writes `{stem}_trans.txt` next to the video, in the form `[HH:MM:SS] …`.

`--asr paraformer` is the recommended engine. Paraformer also sends the `.md` keywords, common words, and a built-in calligraphy glossary as hotwords (names are split out of titles such as `山水-龚贤笔法` → `山水`, `龚贤笔法`, `龚贤`).

Comparison files named `{stem}_trans-paraformer.txt` or `{stem}_trans-whisper.txt` are **not** treated as a finished transcript. The two test lectures already have those comparison files but no `_trans.txt`:

- `2024-06-09 鸢尾鸭子`
- `2024-09-08 山水-龚贤笔法`

A normal batch will transcribe them again and write `_trans.txt` beside the comparison files (~7 and ~11 minutes). To skip them, copy the Paraformer file to `_trans.txt` first, or just let the batch redo them (the current hotword splitting is better than the first 龚贤 run).

### Commands

All from `~/Documents/vids`. Start with a dry run (creates nothing, runs no ASR):

```bash
cd ~/Documents/vids

# See what would happen for the first two production videos that still need work
python3 lecture-transcribe.py --dry-run --limit 2 --asr paraformer
# --limit counts only videos the script would act on, not skipped folders, so
# you may first see many [no production mp4] / [skipped 0-byte/online-only] lines.

# Optional: only create missing .md sidecars, no ASR
python3 lecture-transcribe.py --md-only
```

A short live test (stops after two production videos that still need work, including creating a missing `.md` and running Paraformer):

```bash
python3 lecture-transcribe.py --limit 2 --asr paraformer
```

Full batch, in the background, with a log:

```bash
cd ~/Documents/vids
nohup python3 lecture-transcribe.py --asr paraformer < /dev/null > /tmp/lecture-transcribe.log 2>&1 &
```

The `< /dev/null` matters: without it, `ffmpeg` tries to read the terminal and the shell suspends the background job ("suspended (tty output)"). If that happens, run `kill %1; pkill -f transcript.py; pkill ffmpeg` and start it again with the line above.

```bash

# Watch progress
tail -f /tmp/lecture-transcribe.log
```

Single lecture (writes `{stem}_trans.txt` next to that video; uses `{stem}.md` if present; overwrites an existing `_trans.txt`):

```bash
python3 transcript.py --asr paraformer \
  ~/DropBox/VideoProj/ChinesePaintingLectures-Video/2024-06-09\ 鸢尾鸭子/2024-06-09\ 鸢尾鸭子.mp4
```

Re-run lectures that already have `_trans.txt`:

```bash
python3 lecture-transcribe.py --asr paraformer --force
# or limit the force-run, or use transcript.py on one file as above
```

On a recent scan of the lecture tree there were on the order of 200 dated folders, about 100 with a production `{folder}.mp4`, several dozen still Dropbox online-only / 0-byte, a handful already with `_trans.txt`, and about 60 local lectures still waiting. Those counts move as files finish downloading.

### Expected speed (this Intel i9 Mac, CPU only)

| Lecture | Duration | Paraformer ASR time |
| --- | --- | --- |
| 2024-06-09 鸢尾鸭子 | ~1 h 31 min | 393 s (~6.6 min) |
| 2024-09-08 山水-龚贤笔法 | ~2 h 11 min | 630–634 s (~10.5 min) |

Memory use was about 5 GB per run. A batch of ~60 lectures is on the order of 8–12 hours, so use `nohup`. Whisper `base` is much slower and is not recommended for the full library; `large-v3-turbo` was several hours per lecture in tests.

## 5. Checking results

Open `{stem}_trans.txt` and skim for terms the model often misses. Errors seen in the test lectures include:

- 七瓣 written as 旗瓣 (or the reverse)
- 树干 written as 树杠
- Numbers spelled out in speech, for example 幺六四四

If a name or technical term is wrong, add it to `Keywords:` (or `common words:`) in the lesson `.md` and re-run that lecture with `transcript.py --asr paraformer` or `lecture-transcribe.py --asr paraformer --force`. The existing `.md` is never overwritten by the batch script.

## 6. Troubleshooting

**NumPy 2 / torch crash.** `pip install funasr` may have upgraded NumPy to 2.x. `torch` 2.2.2 then fails at import or runtime. Fix:

```bash
~/.venvs/asr/bin/python -m pip install 'numpy==1.26.4'
~/.venvs/asr/bin/python -c "import torch, numpy, funasr; print(torch.__version__, numpy.__version__, funasr.__version__)"
```

**`--asr paraformer needs the FunASR env at ...`** The default interpreter `~/.venvs/asr/bin/python` is missing. Recreate the env above, or set `VIDS_ASR_PYTHON`.

**First run sits on a model download, or later runs cannot load a model.** Paraformer/VAD/punctuation models cache under `~/.cache/modelscope`. The first run needs network; a failed or partial download can be retried (re-run the same command). Whisper models cache under `~/.cache/whisper-cpp` and are downloaded automatically if missing.

**Grok HTTP 403, "Your newly created team doesn't have any credits or licenses yet."** The key is present but the xAI team has no prepaid API credits. Buy credits at [console.x.ai](https://console.x.ai), or use `--asr paraformer` and ignore Grok.

**`[skipped 0-byte/online-only]`** The production mp4 is not downloaded locally. Make it available in Dropbox and re-run (already-finished `_trans.txt` files will still be skipped).

**`ffmpeg` / `ffprobe` not found.** `brew install ffmpeg`.

## 7. Next week: translation and subtitles

Leave this until the Chinese transcripts have been checked.

- `trans-to-eng.py infile_trans.txt` writes `infile_trans-en.txt`, keeping the `[HH:MM:SS]` timings. Keywords from the sidecar `.md` are kept as `English (中文)`.
- `gen-sub.py infile.mp4 infile_trans.txt` burns Chinese subtitles (`infile-sub.mp4`). `gen-sub.py -v` can also replace the audio with macOS `say` TTS (`infile-sub_ch.mp4` or `infile-sub_en.mp4`).

A how-to for that pass will be added when we do it.
