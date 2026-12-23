"""
Machine translation seam: translate_text(text, target) -> text, target in
{"en", "sw"}.

Why a separate model: llama3.1 (8B) is not reliable at English -> Swahili.
Observed failures were a translation that turned "don't wait for any
symptoms" into roughly "don't forget to follow symptoms", and a re-answer
that said "not dangerous" where the English answer said "still dangerous".
NLLB-200 is a model trained specifically for translation and covers Swahili.
It is still a model, so the same rule applies: check outputs by eye on the
phrases that matter (danger signs, "go to the clinic now").

To swap models later (e.g. a larger NLLB, or a Sunbird translation model),
change MT_MODEL; nothing else calls the model directly.

It runs on the C PU by default (MT_DEVICE=cpu). The GPU's 6 GB is already
mostly taken by llama3.1 in Ollama; putting this model there too would push
Ollama's layers onto the CPU and slow every answer down. A few short
sentences translate in a couple of seconds on CPU. Set MT_DEVICE=cuda if you
have VRAM to spare.

The model loads on the first call (not at service startup).
"""
import os
import re
import threading

MT_MODEL = os.getenv("MT_MODEL", "facebook/nllb-200-distilled-600M")
MT_DEVICE = os.getenv("MT_DEVICE", "cpu")

_CODES = {"en": "eng_Latn", "sw": "swh_Latn"}

# Known NLLB mistakes in this domain. Add to these as you find more, and have
# a native speaker review them.
#
# Seen so far: "midwife" -> "mjomba" (uncle), then "mzazi" (parent);
# "two weeks" -> "majuma mawili" (old-fashioned; people say "wiki mbili").
#
# 1) Before translating to Swahili, put the right word in. NLLB usually copies
#    a word it does not need to translate.
PRE_FIXES = [
    (re.compile(r"\bmidwives\b", re.IGNORECASE), "wakunga"),
    (re.compile(r"\bmidwife\b", re.IGNORECASE), "mkunga"),
]
# 2) After translating, correct what still slipped through. "mzazi" really
#    does mean parent, so it is only corrected where it stands in a list of
#    health workers.
POST_FIXES = [
    (re.compile(r"\bmjomba\b", re.IGNORECASE), "mkunga"),
    (re.compile(r"\bmzazi\b(?=\s*,?\s*(?:au\s+)?(?:daktari|mfamasia|nesi|muuguzi))", re.IGNORECASE), "mkunga"),
    (re.compile(r"(?<=daktari,\s)mzazi\b", re.IGNORECASE), "mkunga"),
    (re.compile(r"\bmajuma\s+mawili\b", re.IGNORECASE), "wiki mbili"),
    (re.compile(r"\bmajuma\s+matatu\b", re.IGNORECASE), "wiki tatu"),
    (re.compile(r"\bmajuma\s+manne\b", re.IGNORECASE), "wiki nne"),
    (re.compile(r"\bmajuma\s+matano\b", re.IGNORECASE), "wiki tano"),
    (re.compile(r"\bmajuma\b", re.IGNORECASE), "wiki"),
    # "wiki" takes "zilizopita" (it was "yaliyopita" for "majuma")
    (re.compile(r"\b(wiki\s+\w+)\s+yaliyopita\b", re.IGNORECASE), r"\1 zilizopita"),
]


def pre_fix(text: str) -> str:
    for pattern, right in PRE_FIXES:
        # keep a capital letter at the start of a sentence
        text = pattern.sub(
            lambda m, r=right: r.capitalize() if m.group(0)[0].isupper() else r, text
        )
    return text


def post_fix(text: str) -> str:
    for pattern, right in POST_FIXES:
        text = pattern.sub(right, text)
    return text


_tokenizer = None
_model = None
_lock = threading.Lock()


def _load():
    global _tokenizer, _model
    with _lock:
        if _model is None:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            _tokenizer = AutoTokenizer.from_pretrained(MT_MODEL)
            _model = AutoModelForSeq2SeqLM.from_pretrained(MT_MODEL).to(MT_DEVICE)
            _model.eval()
    return _tokenizer, _model


def _split_sentences(text: str) -> list[str]:
    # NLLB translates best one sentence at a time; long paragraphs lose
    # clauses. Split on sentence ends and newlines, keep the order.
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def translate_text(text: str, target: str) -> str:
    import torch

    if target not in _CODES:
        raise ValueError(f"unsupported target language: {target!r}")
    source = "sw" if target == "en" else "en"
    tokenizer, model = _load()
    tokenizer.src_lang = _CODES[source]

    out = []
    if target == "sw":
        text = pre_fix(text)
    for sentence in _split_sentences(text):
        inputs = tokenizer(sentence, return_tensors="pt", truncation=True, max_length=256)
        inputs = {k: v.to(MT_DEVICE) for k, v in inputs.items()}
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                forced_bos_token_id=tokenizer.convert_tokens_to_ids(_CODES[target]),
                max_new_tokens=256,
                num_beams=4,
            )
        out.append(tokenizer.batch_decode(generated, skip_special_tokens=True)[0].strip())
    text_out = " ".join(out)
    if target == "sw":
        text_out = post_fix(text_out)
    return text_out


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 3 or sys.argv[1] not in _CODES:
        print('Usage: python mt.py en|sw "text to translate INTO that language"')
        raise SystemExit(1)
    print(translate_text(sys.argv[2], sys.argv[1]))
