# How to transcribe the Chinese painting lectures

This is the setup and batch-transcription guide for this Mac. Translation (`trans-to-eng.py`) is a separate step. Burning Chinese + English subtitles into a new MP4 is covered in section 7.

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

### Shared terms file (common-terms.md)

The lecture root has one shared file, `common-terms.md`, in the same format as each lecture's `.md` (`Language` / `Topic` / `common words` / `Hotwords`). `transcript.py` merges it with the lecture's own `.md`:

- The lecture's `Language`, `Topic` and `Accent` win; the shared values are used only where the lecture `.md` does not set them.
- Keywords, common words and hotwords are combined, with the lecture's terms first and no duplicates.
- `Hotwords:` are only hints for Paraformer. They are never used to rewrite the transcript.

Use `--common-md PATH` to point to a different shared file. Without a shared file, behavior is unchanged. New lecture `.md` files no longer repeat the common words; add lecture-specific `Keywords` there.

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

## 7. Bilingual subtitles (Chinese + English) burned into a new MP4

This is the standard subtitle step. Only the dual-subtitle version is published to YouTube.

Inputs, all in the lecture folder:

- the production video `STEM.mp4`
- a checked Chinese transcript, for example `STEM_trans-revised.txt`
- an English translation with **the same `[HH:MM:SS]` cues**, for example `STEM_trans-revised-en-ai.txt`

Both files must have the same number of cues with the same timestamps, in the same order. Cues that are blank in both files (fillers removed during cleanup) are skipped. If the cues do not line up, the script stops and lists the first mismatches; nothing is rendered.

```bash
cd ~/Documents/vids
D=~/DropBox/VideoProj/ChinesePaintingLectures-Video/"2026-11-08 松鹤-虚谷风格"
S="2026-11-08 松鹤-虚谷风格"
python3 gen-sub.py "$D/$S.mp4" --zh "$D/$S"_trans-revised.txt --en "$D/$S"_trans-revised-en-ai.txt < /dev/null
```

Use the reviewed English file you were given. Do not substitute `trans-to-eng.py` output unless that is the file chosen for publishing.

Outputs, written next to the video (the original MP4 and transcripts are never modified):

| File | What it is |
| --- | --- |
| `STEM_sub-zh-en.mp4` | New video with Chinese (top) and English (bottom) burned in, original audio copied unchanged |
| `STEM_sub-zh-en.zh.srt` | Chinese subtitles |
| `STEM_sub-zh-en.en.srt` | English subtitles |
| `STEM_sub-zh-en.bilingual.srt` | Both languages in each cue, for uploading to YouTube as a subtitle track |
| `STEM_sub-zh-en.ass` | The styled subtitle file used for burn-in (keep or delete) |

The sidecars are deliberately not named `STEM_sub-zh-en.srt`, so players that auto-load a matching `.srt` do not show a second copy over the burned-in subtitles.

If any of those output files already exists, the script stops instead of overwriting it. Move the old files away, or pass `--overwrite` (the input video is still never overwritten). The video is rendered to a hidden partial file and renamed only when ffmpeg succeeds.

Look and timing:

- Default layout (`scroll`): exactly one Chinese line above one English line, so the subtitles cover less of the painting. Soft yellow #FFE14D PingFang SC text for both languages, with a black outline and subtle shadow and no background box, placed low: the bottom is about 10 px above the frame bottom at 1080p, with a tight gap between the lines. Sizes at 1080p: Chinese 90, English 80. The text area is about 88% of the frame width. A line that fits stays centered and still; a line that is too long starts left-aligned, holds about 0.8 s, scrolls smoothly left until its end is visible, and holds about 0.6 s. Each language scrolls on its own, and the text is clipped to the text area. Cues are not split. See "Scroll layout" below.
- Older layout (`--layout stacked`): wrapped lines, Chinese size 100 and English size 80 at 1080p, bottom center. Long lines wrap (Chinese about 24 characters, English about 46), preferring breaks after punctuation.
- In the stacked layout, a cue that would need more than 2 lines in either language is split into sequential chunks, splitting Chinese and English together at punctuation and sharing the cue's time in proportion to text length. The wording is not changed. On the 松鹤 lecture this split 2 cues.
- Two cues with the same timestamp are merged into one subtitle, in both languages.
- Blank cues as end markers: if the final subtitle is followed by a blank cue, it ends at that blank cue's time when the blank comes before its normal end (it stays up at least 1 s). A mid-lecture subtitle whose next cue is blank also ends at that blank, but only when the blank is followed by a long gap (more than 20 s until the next subtitle); other mid-lecture cues are unchanged.
- The final subtitle with no usable trailing blank stays up for a time based on its text length: about 3 s for a short phrase such as 再见。, longer for long text, at most 12 s. This keeps it from covering a closing slideshow.
- Automatic closing-slideshow end (on by default): if no `--final-end`, map entry or `--end-at` applies, gen-sub.py finds where the closing slideshow starts and ends the final subtitle there, for at most 12 s. It first reads the Shotcut project `<stem>.mlt` beside the video: the timeline length must match the video duration (within 0.1 s), and the slideshow is the run of still images at the end of the main video track. If the .mlt is missing or doesn't validate, it falls back to the picture: a hard cut at or after the final cue (within 20 s), followed by still slides separated by further cuts until the end. If neither is confident, the previous timing rules stay. A valid .mlt cut still applies when some cues start after it. `--no-auto-slideshow-end` turns detection off.
- Explicit final end at the cut to the closing slideshow: in bilingual mode gen-sub.py reads `~/.vid-render-queue/final-ends.tsv` (lines `<folder>/<stem>` TAB `HH:MM:SS.sss`, `#` comments allowed) and, if the lecture is listed, ends the final subtitle exactly at that time. This overrides the trailing-blank and text-length rules and is capped at 12 s after the final cue starts. No cue is dropped. `--final-end HH:MM:SS.sss` sets it for one run, `--final-ends-file PATH` uses another map, and `--no-final-ends-file` ignores the map. The map is re-read on every run, so entries can be added while a queue is running; a lecture already rendering is not affected.
- `--end-at HH:MM:SS` (bilingual mode) caps the end of every subtitle at that time and keeps the text of subtitles that start later (see below), for example `--end-at 01:01:33` where a closing slideshow starts.
- Hard cap at the closing slideshow: the earliest applicable time from `--end-at`, `--final-end`, the final-ends map or automatic detection caps every subtitle. It overrides all minimum display times, including a 1.5 s minimum. Times keep centisecond precision; a cut between centiseconds is rounded down, so neither the ASS nor the SRT files show text after it. A cue that starts before the cap and overlaps it ends at the cap. If a cue would otherwise have zero or negative length, it ends at the cap. The text (Chinese and English) of a cue that starts at or after the cap is appended to the preceding subtitle, which then ends at the cap; if there is no preceding subtitle, that text is shown for up to 0.1 s just before the cap. No text is dropped.
- Each subtitle stays up until the next one starts, so a sentence that is still being spoken is not cut off. Only before a gap longer than 20 s (a pause, or the end of the video) is it capped, at 12 s by default.
- Video is re-encoded with `h264_videotoolbox` at 1.15x the source video bitrate (about 3.7x realtime on this Intel i9, so roughly 25-30 minutes for a 1.5-hour lecture). Audio is stream-copied.

Options for reviewing position and size:

```bash
--layout stacked      # older wrapped layout instead of the default scroll layout
--zh-size 90          # Chinese font size at 1080p (default 90 scroll, 100 stacked)
--en-size 80          # English font size at 1080p (default 80)
--margin-v 36         # stacked layout only: distance from the bottom edge, pixels at 1080p (default 36)
--position bottom     # stacked layout only: bottom | bottom-left | bottom-right | top
--style yellow        # default, no box: soft yellow text in both languages with a black outline and subtle shadow
--style box           # white text on a dark semi-transparent box
--style yellow-white  # no box: yellow Chinese and white English
--no-box              # with --style box: white text with a black outline instead of the dark box
--video-bitrate 4M    # override the automatic bitrate
--encoder libx264     # software encoder instead of VideoToolbox
--srt-only            # only write the .srt sidecars
--clip-seconds 60     # render only the first 60 s, for a quick style check
--end-at 01:01:33     # no subtitle after this time (e.g. closing slideshow)
--final-end 01:40:34.080  # end the final subtitle at the cut to the closing slideshow
-o /path/out.mp4      # different output name
```

To preview a subtitle late in the lecture without rendering everything, grab single frames from the source with the styled `.ass` (it always covers the whole lecture, even after a `--clip-seconds` run):

```bash
ffmpeg -nostdin -copyts -ss 00:53:58 -i "$D/$S.mp4" -vf "ass=$D/$S"_sub-zh-en.ass -frames:v 1 preview.jpg
```

Long runs in the background:

```bash
nohup python3 gen-sub.py "$D/$S.mp4" --zh "$D/$S"_trans-revised.txt --en "$D/$S"_trans-revised-en-ai.txt < /dev/null > /tmp/gen-sub-zh-en.log 2>&1 &
tail -f /tmp/gen-sub-zh-en.log
```

The older single-language modes are unchanged: `gen-sub.py infile.mp4 infile_trans.txt` burns one transcript (`infile-sub.mp4`), and `-v` replaces the audio with macOS `say` TTS. Bilingual mode never uses TTS.

### Scroll layout (one line per language, the default)

The default `scroll` layout shows exactly one Chinese line and one English line, so the subtitles cover less of the painting. Each cue stays whole (no splitting into chunks). A line that fits the text area stays centered and still. A line that is too long starts left-aligned, holds for about 0.8 s, scrolls smoothly left until its end is visible, and holds for about 0.6 s. Each language scrolls on its own, and the text is clipped to the text area. Line widths are measured with the real font (fontTools; falls back to an estimate if fontTools is missing).

Scroll defaults: Chinese 90, English 80 (at 1080p), by default soft yellow #FFE14D text in both languages with a black outline and subtle shadow and no background box; the bottom is about 10 px above the frame bottom, with a tight gap between the two lines. The stacked layout stays available as `--layout stacked` (Chinese 100, English 80).

```bash
python3 gen-sub.py "LECTURE.mp4" --zh "LECTURE_trans-revised.txt" --en "LECTURE_trans-revised-en-ai.txt" --overwrite
```

The run prints how many lines scroll and the median and maximum scroll speed.

### Subtitle styles

The default style (`--style yellow`) has no box and uses soft yellow `#FFE14D` for both languages, with a 3.5 px black outline and a subtle 2 px shadow (black at 50% opacity), measured at 1080p. `--style yellow-white` uses the same outline and shadow but makes the English white. The previous style remains available as `--style box`: white text on a dark semi-transparent box (about 81% opaque); `--style box --no-box` gives white text with a black outline. Sizes, layout and scrolling are the same in all styles.
