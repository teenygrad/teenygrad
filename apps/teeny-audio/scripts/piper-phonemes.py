"""Piper's own phonemes for a few texts, for test_espeak_matches_piper.

    python piper-phonemes.py ~/models/piper/reference/phonemes.json   (needs piper-tts)
"""
import json, sys
from piper_tts.phonemize_espeak import EspeakPhonemizer
from pathlib import Path
import piper_tts
p = EspeakPhonemizer(Path(piper_tts.__file__).parent / "espeak-ng-data")
cases = {
  "ru": ["Привет! Как дела?", "В 2026 году мы запустили 3 сервера; это было непросто: всё сломалось, но потом заработало.", "Скажи «hello» по-английски."],
  "en-us": ["Hello, world! How are you today?", "The meeting is at 3:45 p.m. on Dec. 4th; bring 2 laptops.", "Read the README, then run cargo test -- it's quick."],
}
out = [{"voice": v, "text": t, "sentences": p.phonemize(v, t)} for v, ts in cases.items() for t in ts]
Path(sys.argv[1]).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(len(out), "cases")
