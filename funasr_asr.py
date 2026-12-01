#!/usr/bin/env python3
"""FunASR helper for transcript.py (runs in a separate env with torch + funasr).

transcript.py calls this as a subprocess with the interpreter in VIDS_ASR_PYTHON
(default ~/.venvs/asr/bin/python), so funasr/torch never load in the main env.

    python funasr_asr.py --engine paraformer --hotwords "笔 墨" in.wav out.json

Writes JSON: {"engine": ..., "cues": [{"start": s, "end": s, "text": ...}, ...]}
Text is raw model output; transcript.py does script conversion and glossary fixes.
"""

from __future__ import annotations

import argparse
import json
import sys
import time


def run_paraformer(wav: str, hotwords: str, batch_size_s: int) -> list[dict]:
    from funasr import AutoModel

    model = AutoModel(
        model="paraformer-zh",
        vad_model="fsmn-vad",
        vad_kwargs={"max_single_segment_time": 30000},
        punc_model="ct-punc",
        device="cpu",
        disable_update=True,
    )
    # VAD splits the long file; batch_size_s caps seconds of speech per batch,
    # so memory stays bounded on multi-hour lectures.
    res = model.generate(
        input=wav,
        batch_size_s=batch_size_s,
        hotword=hotwords or None,
        sentence_timestamp=True,
    )
    cues: list[dict] = []
    for item in res:
        sents = item.get("sentence_info") or []
        for s in sents:
            text = (s.get("text") or "").strip()
            if text:
                cues.append({"start": s["start"] / 1000.0, "end": s["end"] / 1000.0, "text": text})
        if not sents and (item.get("text") or "").strip():
            cues.append({"start": 0.0, "end": None, "text": item["text"].strip()})
    return cues


def run_sensevoice(wav: str) -> list[dict]:
    import soundfile as sf
    from funasr import AutoModel
    from funasr.utils.postprocess_utils import rich_transcription_postprocess

    vad = AutoModel(model="fsmn-vad", vad_kwargs={"max_single_segment_time": 30000},
                    device="cpu", disable_update=True)
    sv = AutoModel(model="iic/SenseVoiceSmall", device="cpu", disable_update=True)
    audio, sr = sf.read(wav, dtype="float32")
    segs = vad.generate(input=wav)[0]["value"]
    cues: list[dict] = []
    for start_ms, end_ms in segs:
        chunk = audio[int(start_ms * sr / 1000): int(end_ms * sr / 1000)]
        if len(chunk) == 0:
            continue
        r = sv.generate(input=chunk, language="zh", use_itn=True)
        text = rich_transcription_postprocess(r[0]["text"]).strip()
        if text:
            cues.append({"start": start_ms / 1000.0, "end": end_ms / 1000.0, "text": text})
    return cues


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--engine", choices=("paraformer", "sensevoice"), required=True)
    ap.add_argument("--hotwords", default="", help="Space-separated hotwords (paraformer only).")
    ap.add_argument("--batch-size-s", type=int, default=300)
    ap.add_argument("wav")
    ap.add_argument("out_json")
    args = ap.parse_args()
    t0 = time.time()
    if args.engine == "paraformer":
        cues = run_paraformer(args.wav, args.hotwords, args.batch_size_s)
    else:
        cues = run_sensevoice(args.wav)
    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump({"engine": args.engine, "cues": cues}, fh, ensure_ascii=False)
    print(f"funasr {args.engine}: {len(cues)} cues in {time.time() - t0:.1f}s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
