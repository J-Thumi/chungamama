"""
Text-to-speech: text in, audio bytes out, behind one function (synthesize).

Two engines, picked with the TTS_ENGINE environment variable:

  gtts (default)  Google's free web voice. Nothing to download, Swahili and
                  English, sounds a bit robotic. Needs internet, and the TEXT
                  OF THE ANSWER IS SENT TO GOOGLE. An answer can reveal a
                  condition ("bleeding two weeks after birth"), so for a real
                  pilot with mothers use an offline engine.
  mms             Meta's MMS-TTS voices (facebook/mms-tts-swh and
                  facebook/mms-tts-eng), run on this machine: no internet after
                  the first download (about 150 MB each), nothing leaves the
                  server. Check the model card's licence before any commercial
                  use (I believe it is non-commercial, CC-BY-NC 4.0).

  salama          EYEDOL/SALAMA_TTS (Swahili only): a fine-tune of the MMS Swahili
                  voice, run offline from a 114 MB ONNX file with onnxruntime
                  (python -m pip install onnxruntime). Swahili sounded a little
                  better than plain MMS in our listening test. Licence: its card
                  says Apache 2.0 but it is built on MMS (non-commercial, I
                  believe), so ask the author before any commercial use.

One engine per language. With nothing set, Swahili uses salama and English uses
gtts. TTS_ENGINE sets one engine for both, and TTS_ENGINE_SW / TTS_ENGINE_EN
override a single language. Remember gTTS sends the
text to Google, and that is also what happens if every offline engine fails and
the fallback below reaches gtts.

If the chosen engine fails, the other one is tried, so a missing internet
connection or a missing model does not leave a mother with no voice.

Before anything is spoken the text is cleaned (speakable): bullets and
markdown are removed, and numbers are written out as words. That matters most
for the emergency numbers: "999 au 112" is read digit by digit
("tisa tisa tisa ... moja moja mbili") instead of as "nine hundred and ninety
nine", and MMS cannot read digits at all.

Usage:
    from tts import synthesize
    audio_bytes, media_type = synthesize("Nenda kliniki mara moja.", "sw")
"""
import io
import os
import re
import threading
from collections import OrderedDict

# Default engine per language: Swahili is spoken on this machine (salama), English
# by gtts. Override with environment variables if needed:
#   TTS_ENGINE            one engine for both languages
#   TTS_ENGINE_SW / _EN   one language only (wins over TTS_ENGINE)
DEFAULT_ENGINES = {"sw": "salama", "en": "gtts"}
TTS_ENGINE = os.getenv("TTS_ENGINE", "").strip().lower()  # "" means not set


def engine_for(language: str) -> str:
    """The engine chosen for this language (see the comment above)."""
    return (os.getenv(f"TTS_ENGINE_{language.upper()}", "").strip().lower()
            or TTS_ENGINE
            or DEFAULT_ENGINES[language])

MMS_MODELS = {"sw": "facebook/mms-tts-swh", "en": "facebook/mms-tts-eng"}
MAX_CHARS = 3000

# ---- cleaning the text so it is spoken, not read out symbol by symbol -------

_SW_ONES = ["sifuri", "moja", "mbili", "tatu", "nne", "tano", "sita", "saba", "nane", "tisa"]
_SW_TENS = {1: "kumi", 2: "ishirini", 3: "thelathini", 4: "arobaini", 5: "hamsini",
            6: "sitini", 7: "sabini", 8: "themanini", 9: "tisini"}
_EN_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
            "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
            "seventeen", "eighteen", "nineteen"]
_EN_TENS = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty", 6: "sixty", 7: "seventy",
            8: "eighty", 9: "ninety"}


def _number_words(n: int, language: str) -> str:
    """0 to 99 as words. Anything longer is spoken digit by digit instead."""
    if language == "sw":
        if n < 10:
            return _SW_ONES[n]
        tens, ones = divmod(n, 10)
        return _SW_TENS[tens] if ones == 0 else f"{_SW_TENS[tens]} na {_SW_ONES[ones]}"
    if n < 20:
        return _EN_ONES[n]
    tens, ones = divmod(n, 10)
    return _EN_TENS[tens] if ones == 0 else f"{_EN_TENS[tens]} {_EN_ONES[ones]}"


def _digits(s: str, language: str) -> str:
    return " ".join(_SW_ONES[int(c)] if language == "sw" else _EN_ONES[int(c)] for c in s)


def speakable(text: str, language: str) -> str:
    """Plain sentences a voice can read. See the module docstring."""
    t = text.replace("\r", "")
    # bullets and markdown: turn into pauses
    t = re.sub(r"(?m)^\s*[\*\-•]\s+", ". ", t)
    t = re.sub(r"(?<=\S)\s+[\*•]\s+", ". ", t)  # bullets run together on one line
    t = re.sub(r"[\*_`#>]+", " ", t)
    t = re.sub(r"\s*\n+\s*", ". ", t)
    # numbers: 1 or 2 digits as words, longer (999, 112, phone numbers) digit by digit
    t = re.sub(r"\d+", lambda m: _number_words(int(m.group()), language)
               if len(m.group()) <= 2 else _digits(m.group(), language), t)
    # tidy: ". ." , ":." and repeated punctuation, then spaces
    t = re.sub(r"\s+([.,!?;:])", r"\1", t)
    t = re.sub(r"([.!?:;])(?:\s*[.!?:;])+", r"\1", t)
    t = re.sub(r"\s{2,}", " ", t).strip()
    return t.lstrip(". ").strip()


# ---- engines ----------------------------------------------------------------

def _gtts(text: str, language: str) -> tuple[bytes, str]:
    from gtts import gTTS

    buf = io.BytesIO()
    gTTS(text=text, lang=language).write_to_fp(buf)
    return buf.getvalue(), "audio/mpeg"


_mms_cache: dict = {}
_mms_lock = threading.Lock()


def _mms(text: str, language: str) -> tuple[bytes, str]:
    import wave

    import numpy as np
    import torch
    from transformers import AutoTokenizer, VitsModel

    with _mms_lock:
        if language not in _mms_cache:
            name = MMS_MODELS[language]
            _mms_cache[language] = (AutoTokenizer.from_pretrained(name),
                                    VitsModel.from_pretrained(name).eval())
    tokenizer, model = _mms_cache[language]

    # VITS handles a few sentences at a time well; speak long answers in pieces.
    pieces = [p for p in re.split(r"(?<=[.!?])\s+", text) if p.strip()]
    chunks = []
    for piece in pieces:
        inputs = tokenizer(piece, return_tensors="pt")
        if inputs["input_ids"].shape[-1] == 0:
            continue
        with torch.no_grad():
            chunks.append(model(**inputs).waveform[0].cpu().numpy())
        chunks.append(np.zeros(int(model.config.sampling_rate * 0.25), dtype=np.float32))  # short pause
    if not chunks:
        raise RuntimeError("nothing to speak")
    pcm = (np.clip(np.concatenate(chunks), -1, 1) * 32767).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(model.config.sampling_rate))
        w.writeframes(pcm.tobytes())
    return buf.getvalue(), "audio/wav"


_salama_cache: dict = {}


def _salama(text: str, language: str) -> tuple[bytes, str]:
    """Swahili only. Runs EYEDOL/SALAMA_TTS from its ONNX file."""
    import wave

    import numpy as np

    if language != "sw":
        raise RuntimeError("salama speaks Swahili only")
    with _mms_lock:
        if "m" not in _salama_cache:
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download
            from transformers import AutoTokenizer
            path = hf_hub_download("EYEDOL/SALAMA_TTS", "swahili_tts.onnx")
            _salama_cache["m"] = (AutoTokenizer.from_pretrained(MMS_MODELS["sw"]),
                                  ort.InferenceSession(path, providers=["CPUExecutionProvider"]))
    tokenizer, session = _salama_cache["m"]
    input_name = session.get_inputs()[0].name  # this export has a single input: the token ids

    pieces = [p for p in re.split(r"(?<=[.!?])\s+", text) if p.strip()]
    chunks = []
    for piece in pieces:
        ids = tokenizer(piece, return_tensors="np")["input_ids"].astype("int64")
        if ids.shape[-1] == 0:
            continue
        wav = np.asarray(session.run(None, {input_name: ids})[0], dtype=np.float32).squeeze()
        chunks.append(wav)
        chunks.append(np.zeros(int(16000 * 0.25), dtype=np.float32))  # short pause
    if not chunks:
        raise RuntimeError("nothing to speak")
    pcm = (np.clip(np.concatenate(chunks), -1, 1) * 32767).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm.tobytes())
    return buf.getvalue(), "audio/wav"


_ENGINES = {"gtts": _gtts, "mms": _mms, "salama": _salama}

# Same answer spoken twice (the Listen button pressed again) is not synthesised
# twice. Small and in memory; resets when the service restarts.
_cache: "OrderedDict[tuple, tuple[bytes, str]]" = OrderedDict()
_CACHE_SIZE = 40


def synthesize(text: str, language: str, engines: dict | None = None) -> tuple[bytes, str]:
    """Returns (audio bytes, media type). language is 'sw' or 'en', the same
    two values detect_language() uses. `engines` is for tests."""
    if language not in ("sw", "en"):
        raise ValueError(f"Unsupported language: {language!r} (expected 'sw' or 'en')")
    if len(text) > MAX_CHARS:
        raise ValueError(f"Text too long to speak ({len(text)} characters, limit {MAX_CHARS})")
    spoken = speakable(text, language)
    if not spoken:
        raise ValueError("Nothing to speak")

    table = engines or _ENGINES
    chosen = engine_for(language)
    key = (chosen, language, spoken)
    if engines is None and key in _cache:
        _cache.move_to_end(key)
        return _cache[key]

    # fall back to the other offline engines first; gtts (sends text to Google) last
    order = [chosen] + sorted((e for e in table if e != chosen), key=lambda e: e == "gtts")
    errors = []
    for name in order:
        if name not in table:
            continue
        try:
            result = table[name](spoken, language)
            print(f"[tts] {language} spoken by {name}")
            if engines is None:
                _cache[key] = result
                while len(_cache) > _CACHE_SIZE:
                    _cache.popitem(last=False)
            return result
        except Exception as e:
            print(f"[tts] engine {name!r} failed: {e}")
            errors.append(f"{name}: {e}")
    raise RuntimeError("; ".join(errors))


def speak(text: str, language: str, output_path: str) -> str:
    """Writes the audio to a file (kept for query.py / command-line use)."""
    audio, _ = synthesize(text, language)
    with open(output_path, "wb") as f:
        f.write(audio)
    return output_path


if __name__ == "__main__":
    # `python tts.py` writes one clip per engine for the urgent sentence, so you
    # can listen to both and compare. Files: sample_<engine>_<lang>.<ext>
    urgent = {
        "sw": "MUHIMU: Hii inaweza kuwa dharura. Nenda kwenye kituo cha afya au hospitali iliyo karibu sasa hivi. Ukihitaji msaada wa haraka piga 999 au 112.",
        "en": "IMPORTANT: This could be an emergency. Go to the nearest health facility or hospital now. If you need urgent help, call 999 or 112.",
    }
    for engine, fn in _ENGINES.items():
        for lang, text in urgent.items():
            try:
                audio, media = fn(speakable(text, lang), lang)
                ext = "mp3" if media == "audio/mpeg" else "wav"
                path = f"sample_{engine}_{lang}.{ext}"
                with open(path, "wb") as f:
                    f.write(audio)
                print("wrote", path)
            except Exception as e:
                print(f"{engine}/{lang} failed: {e}")
    print("What the voice is given (Swahili):", speakable(urgent["sw"], "sw"))
