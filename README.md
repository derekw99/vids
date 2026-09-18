# vids

Command-line tools to transcribe a video, translate the transcript, and burn subtitles (optional TTS dub) back onto the picture.

Built around a Chinese painting / calligraphy lesson workflow, but the same three scripts work on any `infile.mp4` plus an optional `infile.md` sidecar.

## Pipeline

```text
infile.mp4  (+ optional infile.md)
      |
      v
transcript.py          -->  infile_trans.txt
      |
      v
trans-to-eng.py        -->  infile_trans-en.txt
      |
      +--> gen-sub.py              -->  infile-sub.mp4          (subs, original audio)
      +--> gen-sub.py -v           -->  infile-sub_ch.mp4       (subs + Chinese TTS)
      +--> gen-sub.py -v ...-en.txt -->  infile-sub_en.mp4      (subs + English TTS)
```

Each script also writes an `.srt` next to the output video when you run `gen-sub.py`.

## Requirements

| Tool | Used by | Notes |
| --- | --- | --- |
| Python 3.10+ | all | Scripts are standalone `python3` files |
| [ffmpeg](https://ffmpeg.org/) + ffprobe | all | `brew install ffmpeg` |
| [whisper.cpp](https://github.com/ggerganov/whisper.cpp) CLI *or* `openai-whisper` | `transcript.py` | Models download into `~/.cache/whisper-cpp` |
| `zhconv` | Chinese script normalize | `pip install zhconv` |
| `pypinyin` | homophone glossary fixes | `pip install pypinyin` |
| macOS `say` | `gen-sub.py -v` | Default voices: Eddy (US English) / Eddy (China mainland) |
| `XAI_API_KEY` | `transcript.py --ai` | Optional Grok pass over the Chinese transcript |

`.mp4` / `.mov` files are gitignored. Keep source video next to the scripts; only text artifacts belong in the repo.

## Sidecar metadata (`infile.md`)

Place a markdown file with the **same stem** as the video. Keys can be English or Chinese. Example:

```markdown
Language: Simplified Chinese
Topic: 山水画 · 王翎风格
Common words: 笔画, 笔法, 起笔, 行笔, 收笔
Keywords: 王翎, 王石谷, 篆书, 甲骨文
```

What the sidecar does:

- Sets Whisper language and simplified vs traditional conversion.
- Seeds the ASR prompt with topic + glossary.
- Corrects common homophones (`撞输` → `篆书`, `用比` → `用笔`).
- Tells `trans-to-eng.py` which terms to keep bilingual: `Wang Hui (王翎)`.
- Tells `gen-sub.py` to show both languages on screen while TTS reads only one.

Built-in keyword English map includes `王翎` / `王石谷`, `篆书`, `甲骨文`. Unknown keywords are translated on the fly.

## Usage

Working directory = this repo. Replace `infile` with your video stem (the sample lesson uses `2026-03-29 山水-王翎风格`).

### 1. Transcribe

```bash
python3 transcript.py infile.mp4
# options:
#   --model small          # whisper.cpp model (default: base)
#   --language zh          # override sidecar
#   --md path/to/hints.md
#   --force-asr            # ignore embedded subtitle tracks
#   --chunk-seconds 180    # windowed ASR to stop Whisper loops
#   --ai                   # extra Grok cleanup (needs XAI_API_KEY)
```

Writes `infile_trans.txt` as timestamped cues:

```text
[00:01:14] 这一课讲篆书的起笔。
```

If the file already has a subtitle stream, that is extracted first. Otherwise audio is pulled with ffmpeg and sent to Whisper. Leading silence is skipped so timestamps follow the video clock, not `00:00:00`.

### 2. Translate to English

```bash
python3 trans-to-eng.py infile_trans.txt
#   --md infile.md
#   -o custom_trans-en.txt
```

Writes `infile_trans-en.txt`. Timing is unchanged. Keywords become `English (中文)` so a subtitle can show both.

Uses Google Translate (mobile page) with MyMemory as fallback. Needs network.

### 3. Burn subtitles (and optional voice)

```bash
# original audio + bottom subtitles
python3 gen-sub.py infile.mp4 infile_trans.txt

# Chinese TTS dub + bilingual keyword subs
python3 gen-sub.py -v infile.mp4 infile_trans.txt

# English TTS dub
python3 gen-sub.py -v infile.mp4 infile_trans-en.txt

#   --voice "Eddy (English (US))"
#   --md infile.md
#   -o out.mp4
```

Outputs:

| Command | Video | Sidecar SRT |
| --- | --- | --- |
| `gen-sub.py` | `infile-sub.mp4` | `infile-sub.srt` |
| `gen-sub.py -v` + Chinese transcript | `infile-sub_ch.mp4` | `infile-sub_ch.srt` |
| `gen-sub.py -v` + English transcript | `infile-sub_en.mp4` | `infile-sub_en.srt` |

Keyword rule with `-v`: voice reads the English half; the burned subtitle keeps `English (中文)` (or `中文 (English)` on a Chinese track).

TTS is macOS `say`. Clips that overrun the next cue are sped up with ffmpeg `atempo`.

## Sample files in this repo

Lesson: **2026-03-29 山水-王翎风格** (Wang Hui–style landscape).

- `2026-03-29 山水-王翎风格.md` — language / topic / keywords
- `2026-03-29 山水-王翎风格_trans.txt` — Chinese transcript
- `2026-03-29 山水-王翎风格_trans-en.txt` — English transcript
- `2026-03-29 山水-王翎风格-sub.srt` — burned-subtitle track

The source `.mp4` is not committed (see `.gitignore`).

## Show a demo on the GitHub README

GitHub will not play a video that lives in the git tree. It *will* play a clip you attach in the web editor:

1. Open this file on github.com and click the pencil.
2. Drag a short H.264 `.mp4` (≤10 MB on a free plan, ≤100 MB on a paid plan) into the editor.
3. Leave the pasted assets URL on its own line, for example:

```markdown
https://github.com/derekw99/vids/assets/199034775/<id>
```

GitHub renders that URL as an inline player. Do not wrap it in `![]()` image syntax.

For a YouTube upload instead:

```markdown
[![Watch the demo](https://img.youtube.com/vi/VIDEO_ID/hqdefault.jpg)](https://www.youtube.com/watch?v=VIDEO_ID)
```

## Roadmap

From `to-do.txt`:

- Keep tightening Chinese ASR with the sidecar glossary (and optional `--ai`).
- Confirm transcript start times follow real video time, not a zeroed clock.
- Condense a lesson into a ~1 minute cut: selected scenes, paintings at the end, 4× on brush-work.

## License

Personal project. Add a license file if you want others to reuse the scripts.
