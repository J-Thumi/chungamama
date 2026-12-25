"""
Speech-to-text seam: transcribe(audio_path, language) -> text.

Loads the WAV with soundfile and hands the samples to the model, so ffmpeg is
NOT needed (passing a filename to the transformers pipeline needs ffmpeg).
The frontend sends 16 kHz mono WAV.

Default model is openai/whisper-small (open weights, multilingual incl.
Swahili), chosen 2026-12-25 because the intended fine-tuned checkpoint
(chungamama_asr_merged) was never present on the server and Sunbird's
SunflowerASR is gated. Whisper-small runs acceptably on this CPU-only box
(~5 s for a short clip once warm, ~1 GB RAM) and its Swahili is good enough
for the check-and-correct input box, though a fine-tuned model would hear
Swahili better. To swap in the fine-tuned checkpoint or SunflowerASR later,
set ASR_MODEL only (SunflowerASR also needs its terms accepted + HF_TOKEN);
both are Whisper-architecture, so nothing else here changes.

Env:
  ASR_MODEL   default openai/whisper-small
  ASR_DEVICE  cpu (default) | cuda
Loads lazily on the first call; service.py warms it up at startup so the
first real recording is not the slow one. First ever run downloads ~1 GB
into the HF cache (persisted at /models/hf in production).
"""
import os
import threading
import numpy as np

ASR_MODEL = os.getenv("ASR_MODEL", "openai/whisper-small")
ASR_DEVICE = os.getenv("ASR_DEVICE", "cpu").strip().lower()

# Below this peak (0..1) a clip is treated as silence.
SILENCE_PEAK = 0.01
# What Whisper-style models typically output for silence or noise.
HALLUCINATIONS = {"you", "thank you", "thanks for watching", "bye", "bye bye"}

_state = None
_lock = threading.Lock()


def _load():
    global _state
    with _lock:
        if _state is None:
            import torch
            from transformers import WhisperForConditionalGeneration, WhisperProcessor

            use_gpu = ASR_DEVICE == "cuda" and torch.cuda.is_available()
            dtype = torch.float16 if use_gpu else torch.float32
            processor = WhisperProcessor.from_pretrained(ASR_MODEL)
            model = WhisperForConditionalGeneration.from_pretrained(ASR_MODEL, dtype=dtype)
            model.to("cuda" if use_gpu else "cpu").eval()
            _state = (processor, model, dtype, "cuda" if use_gpu else "cpu")
        return _state


def warmup() -> None:
    """Load the model and run one throwaway decode, so the first real
    recording does not pay the load + first-generate cost (~1 min cold)."""
    import torch

    processor, model, dtype, device = _load()
    feats = processor(np.zeros(16000, dtype="float32"), sampling_rate=16000,
                      return_tensors="pt").input_features
    with torch.no_grad():
        model.generate(feats.to(device, dtype), language="sw", task="transcribe",
                       num_beams=1, do_sample=False, max_new_tokens=8)


def _read_audio(path: str) -> np.ndarray:
    import soundfile as sf
    audio, sr = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:  # the app already sends 16 kHz; this is for ad-hoc CLI tests
        n = int(round(len(audio) * 16000 / sr))
        audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype("float32")
    return audio


def transcribe(audio_path: str, language: str = "sw") -> str:
    """Transcript of a clip (30 s max). language: "sw" (also use for
    code-switched speech) or "en"."""
    audio = _read_audio(audio_path)[: 16000 * 30]
    # Whisper-style models invent a word ("You.", "Thank you.") when given
    # silence or near-silence. Refuse that before loading or running the model.
    # An empty string makes the app tell the person it couldn't hear them.
    if len(audio) < 16000 * 0.5 or float(np.max(np.abs(audio), initial=0.0)) < SILENCE_PEAK:
        return ""

    import torch

    processor, model, dtype, device = _load()
    if language not in ("sw", "en"):
        language = "sw"
    feats = processor(audio, sampling_rate=16000, return_tensors="pt").input_features
    # Cap decode length by clip length; EOS normally stops it far sooner.
    max_tokens = min(440, int(30 * len(audio) / 16000) + 32)
    with torch.no_grad():
        ids = model.generate(
            feats.to(device, dtype),
            language=language,
            task="transcribe",
            num_beams=1,
            do_sample=False,
            max_new_tokens=max_tokens,
        )
    text = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
    # Known filler the model emits on noise. Not a real question for this app.
    if text.strip(" .!?,").lower() in HALLUCINATIONS:
        return ""
    return text


if __name__ == "__main__":
    import sys

    if len(sys.argv) not in (2, 3):
        print("Usage: python asr.py clip.wav [sw|en]")
        raise SystemExit(1)
    print(transcribe(sys.argv[1], sys.argv[2] if len(sys.argv) == 3 else "sw"))
