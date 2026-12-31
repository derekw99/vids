# vids

Transcribe a video, translate the transcript, and burn subtitles (optional TTS dub) back onto the picture.

Aimed at Chinese painting / calligraphy lessons, but the three scripts work on any `infile.mp4` plus an optional `infile.md` sidecar.

To install the engines and batch-transcribe the lecture library, see [how-to.md](how-to.md).

## Demo

> **No clip attached yet.** GitHub only plays videos uploaded through the web editor, not files committed to the repo.
>
> 1. Open [this README](https://github.com/derekw99/vids/blob/main/README.md) and click the pencil.
> 2. Drag a short H.264 `.mp4` into the editor (≤10 MB on a free plan, ≤100 MB on paid).
> 3. GitHub pastes an assets URL. Move that URL onto its own line **in place of this block**. Do not wrap it in `![]()`.
>
> Good clip to attach: a 20–60s cut of `infile-sub.mp4` or `infile-sub_en.mp4`.

<!-- After drag-and-drop, replace the block above with a bare URL, e.g.
https://github.com/derekw99/vids/assets/199034775/<id>
-->

YouTube instead:

```markdown
[![Watch the demo](https://img.youtube.com/vi/VIDEO_ID/hqdefault.jpg)](https://www.youtube.com/watch?v=VIDEO_ID)
```

## Pipeline

```text
infile.mp4  (+ optional infile.md)
      |
      v
transcript.py           -->  infile_trans.txt
      |
      v
trans-to-eng.py         -->  infile_trans-en.txt
      |
      +--> gen-sub.py                 -->  infile-sub.mp4       (subs, original audio)
      +--> gen-sub.py -v              -->  infile-sub_ch.mp4    (subs + Chinese TTS)
      +--> gen-sub.py -v …-en.txt     -->  infile-sub_en.mp4    (subs + English TTS)
```

`gen-sub.py` also writes a matching `.srt` next to the output video.

## Requirements

| Tool | Used by | Notes |
| --- | --- | --- |
| Python 3.10+ | all | Standalone scripts |
| [ffmpeg](https://ffmpeg.org/) + ffprobe | all | `brew install ffmpeg` |
| [whisper.cpp](https://github.com/ggerganov/whisper.cpp) CLI *or* `openai-whisper` | `transcript.py` | Models land in `~/.cache/whisper-cpp` |
| `zhconv` | script normalize | `pip install zhconv` |
| `pypinyin` | homophone fixes | `pip install pypinyin` (without it the pinyin fixes are skipped, with a warning) |
| macOS `say` | `gen-sub.py -v` | Eddy (US English) / Eddy (China mainland) |
| `XAI_API_KEY` | `transcript.py --ai` | Optional Grok cleanup |
| [FunASR](https://github.com/modelscope/FunASR) env | `transcript.py --asr paraformer` / `sensevoice` | Separate Python env (torch + `funasr`, `numpy<2`) at `~/.venvs/asr`, or set `VIDS_ASR_PYTHON`; models cache in `~/.cache/modelscope` |

`.mp4` / `.mov` are gitignored. Keep source video next to the scripts.

## Sidecar metadata (`infile.md`)

Same stem as the video. Keys can be English or Chinese:

```markdown
Language: Simplified Chinese
Topic: 山水画 · 王翚风格
Common words: 笔画, 笔法, 起笔, 行笔, 收笔
Keywords: 王翚, 王石谷, 篆书, 甲骨文
Accent: Southern Chinese (zh/z, ch/c, sh/s, -n/-ng)
```

`Accent` (or `口音`) is optional. A region (`Southern Chinese`, `南方口音`) or explicit pairs (`zh/z`, `ch/c`, `sh/s`, `-n/-ng`, `l/n`, `平翘舌`, `前后鼻音`) make the homophone fix treat those sounds as equal, and are passed to the `--ai` prompt.

That file:

- Sets Whisper language and simplified vs traditional conversion (Chinese with no `.md`, or with just "Chinese", defaults to Simplified)
- Seeds the ASR prompt with topic + glossary
- Fixes common homophones (`撞输` → `篆书`, `用比` → `用笔`)
- Keeps keywords bilingual in English: `Wang Hui (王翚)`
- Shows both languages on screen while TTS reads only one

Built-in English map: `王翚` / `王石谷`, `篆书`, `甲骨文`. Other keywords are translated on the fly.

## Usage

Run from this repo. Swap `infile` for your stem (sample lesson: `2026-03-29 山水-王翚风格`).

### 1. Transcribe

```bash
python3 transcript.py infile.mp4
#   --asr paraformer       # local FunASR Paraformer-zh (+VAD, punctuation, .md hotwords); best on Chinese in tests
#   --asr whisper|grok|sensevoice|auto   # default: auto (Grok if XAI_API_KEY, else Whisper)
#   --model small          # Whisper model, default: base
#   --language zh          # overrides sidecar
#   --md path/to/hints.md
#   --force-asr            # ignore embedded subtitles
#   --chunk-seconds 180    # windowed ASR (stops Whisper loops)
#   --ai                   # Grok cleanup (needs XAI_API_KEY)
```

Writes `infile_trans.txt`:

```text
[00:01:14] 这一课讲篆书的起笔。
```

Embedded subtitles are used when present; otherwise ffmpeg extracts audio for Whisper. Leading silence is skipped so timestamps follow the video clock.

### 2. Translate to English

```bash
python3 trans-to-eng.py infile_trans.txt
#   --md infile.md
#   -o custom_trans-en.txt
```

Writes `infile_trans-en.txt` with the same timing. Keywords become `English (中文)`. Uses Google Translate (mobile) with MyMemory as fallback — needs network.

### 3. Burn subtitles (and optional voice)

```bash
python3 gen-sub.py infile.mp4 infile_trans.txt                 # original audio
python3 gen-sub.py -v infile.mp4 infile_trans.txt              # Chinese TTS
python3 gen-sub.py -v infile.mp4 infile_trans-en.txt           # English TTS
#   --voice "Eddy (English (US))"
#   --md infile.md
#   -o out.mp4             # existing outputs are overwritten
#   --max-sub-seconds 7    # longest time one subtitle stays on screen
```

| Command | Video | SRT |
| --- | --- | --- |
| `gen-sub.py` | `infile-sub.mp4` | `infile-sub.srt` |
| `gen-sub.py -v` + Chinese transcript | `infile-sub_ch.mp4` | `infile-sub_ch.srt` |
| `gen-sub.py -v` + English transcript | `infile-sub_en.mp4` | `infile-sub_en.srt` |

#### Bilingual subtitles (Chinese + English, original audio)

```bash
python3 gen-sub.py "STEM.mp4" --zh "STEM_trans-revised.txt" --en "STEM_trans-revised-en-ai.txt" < /dev/null
```

Writes `STEM_sub-zh-en.mp4` with one Chinese line above one English line (large soft yellow #FFE14D text in both languages, with a black outline and subtle shadow and no box, near the bottom edge; a line too long for the width scrolls slowly left), keeping the original audio, plus `STEM_sub-zh-en.zh.srt`, `.en.srt` and `.bilingual.srt`. The two transcripts must share the same `[HH:MM:SS]` cues; blank cues are skipped, and a mismatch stops the run. Existing outputs are not overwritten unless `--overwrite` is given. Size and position: `--zh-size`, `--en-size`, `--margin-v`, `--position`. The default is `--style yellow`; `--style box` restores white text on a dark box (combined with `--no-box`, white outlined text), and `--style yellow-white` uses yellow Chinese and white English without a box. `--layout stacked` gives the older wrapped layout (Chinese 100, long cues split into chunks). See [how-to.md](how-to.md#7-bilingual-subtitles-chinese--english-burned-into-a-new-mp4).

With `-v`, the voice reads the English half of a keyword; the burned subtitle keeps both (`English (中文)` or `中文 (English)`). Each subtitle stays up for a reading-speed estimate (1.2–7 s, never past the next cue), so lines do not linger through silent painting. Overlong TTS cues are sped up with ffmpeg `atempo`. TTS is macOS `say`.

## Sample files

Lesson: **2026-03-29 山水-王翚风格** (Wang Hui–style landscape).

- `2026-03-29 山水-王翚风格.md` — language / topic / keywords
- `2026-03-29 山水-王翚风格_trans.txt` — Chinese transcript
- `2026-03-29 山水-王翚风格_trans-en.txt` — English transcript
- `2026-03-29 山水-王翚风格-sub.srt` — subtitle track

Source video stays local (`.gitignore`).

## Roadmap

From `to-do.txt`:

- Tighten Chinese ASR with the sidecar glossary and optional `--ai`
- Keep transcript start times on the real video clock
- Condense a lesson to ~1 minute: selected scenes, paintings at the end, 4× on brush-work

## License

Personal project. Add a license file if you want others to reuse the scripts.
