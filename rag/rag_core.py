"""
Shared RAG logic used by BOTH query.py (CLI, for your own testing) and
service.py (the HTTP service that backend/app/routers/assistant.py
actually calls in production).

This file is the seam described in the project plan: retrieval, language
handling, classification, and generation all live here ONCE. query.py and
service.py are thin front ends over the same functions, so nothing behind
this file needs to change if you later swap the embedding model, add a
real ML classifier, or point OLLAMA_MODEL at a fine-tuned checkpoint.

Written in plain Python, not a LangChain "chain" — see README for why.
"""
import asyncio
import json
import os
import re
import uuid
import sys

# Windows-specific fix — see ingest.py for why this is needed.
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from dotenv import load_dotenv
import ollama
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_postgres import PGEngine, PGVectorStore

load_dotenv()

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg://chungamama:chungamama@db:5432/chungamama",
)
TABLE_NAME = "moh216_chunks"

# BAAI/bge-m3: a retrieval-tuned multilingual embedding model (not just a
# general sentence-similarity model like the old MiniLM). On MIRACL's
# Swahili benchmark it scores 78.6 nDCG@10 (dense) vs multilingual-e5-large's
# 74.9 — a real, Swahili-specific, published gap, not a reputation claim.
# This MUST match the model used in ingest.py, and VECTOR_SIZE must match
# this model's output dimension (1024 for bge-m3, vs 384 for the old
# MiniLM model) — changing either one without the other breaks retrieval
# silently (cosine similarity on mismatched dimensions doesn't error, it
# just returns garbage), so treat these two constants as a pair.
EMBEDDING_MODEL = "BAAI/bge-m3"
VECTOR_SIZE = 1024

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")  # llama3.2 (3B) is the default: it is what
                           # the CPU-only production server can actually run.
                           # On a GPU machine set OLLAMA_MODEL=llama3.1 (8B);
                           # a Q4 quant of the 8B model is
                           # ~4.7GB, fits comfortably in 6GB VRAM. This was
                           # the ONE line that needed to change for that —
                           # everything else (prompt, retrieval, classify())
                           # stays exactly the same. If it's still slow after
                           # this, confirm Ollama is actually using the GPU
                           # (`ollama ps` should show a GPU name/percentage,
                           # not "100% CPU") rather than assuming the model
                           # swap alone fixes it.

TOP_K = 3  # how many chunks go into the prompt per question
# How many candidates to fetch. Risk is judged from the CURATED (intent-tagged)
# chunks among these candidates, not only the top TOP_K, so a pile of PDF
# chunks (which have no intent) can't push the danger-sign chunk out of view
# and quietly make a dangerous question look low-risk.
CANDIDATE_K = 15
# Curated chunks farther than this are ignored for risk (unrelated question).
RISK_MAX_DISTANCE = float(os.getenv("RISK_MAX_DISTANCE", "0.5"))
# A short follow-up ("it's been 4 hours", "yes") only makes sense with the
# previous question, so only then is the previous question searched/flagged
# with it. A long, new message stands alone: otherwise one bleeding message
# makes every later message HIGH and drags retrieval back to bleeding.
FOLLOWUP_MAX_TOKENS = 6

# --- language detection ---------------------------------------------------
# Deliberately a transparent word-list heuristic, not a model call or an
# external library — all it actually has to decide is "overwhelmingly
# English" vs "everything else", since pure-Swahili AND mixed/code-switched
# text get the SAME treatment (respond in Swahili) under the project's
# language policy.

ENGLISH_MARKERS = {
    "the", "is", "are", "was", "were", "what", "when", "where", "why", "how",
    "and", "or", "but", "with", "for", "from", "this", "that", "these",
    "my", "your", "i", "you", "he", "she", "it", "we", "they", "am",
    "can", "should", "would", "will", "do", "does", "did", "have", "has",
    "pain", "hurt", "hurts", "hurting", "feel", "feeling", "pregnant",
    "pregnancy", "baby", "doctor", "clinic", "hospital", "sick", "help",
    "please", "since", "morning", "yesterday", "today", "week", "weeks",
    "month", "months",
    # Added so short, valid English replies ("Seek care immediately.") are
    # recognised as English when we validate a translation. None of these
    # are Swahili words.
    "to", "a", "an", "of", "in", "on", "at", "if", "not", "be", "go",
    "seek", "care", "immediately", "right", "away", "as", "because",
}

SWAHILI_MARKERS = {
    "na", "ya", "wa", "ni", "kwa", "hii", "huu", "hiyo", "yangu", "wangu",
    "nina", "ninaumwa", "naumwa", "nafaa", "nianze", "nifanye", "nini",
    "lini", "wapi", "vipi", "mimba", "mtoto", "watoto", "maumivu", "makali",
    "daktari", "kliniki", "hospitali", "mgonjwa", "msaada", "tafadhali",
    "mimi", "wewe", "yeye", "sisi", "wao", "leo", "jana", "asubuhi",
    "miezi", "wiki", "siku", "kichwa", "tumbo", "miguu", "damu", "homa",
}

# Direction-specific phrases checked first, so "translate that to swahili"
# doesn't get mistaken for a request to translate TO English.
TO_ENGLISH_CUES = (
    "to english", "in english", "into english", "kwa kiingereza",
    "english please", "in inglish", "to en", "in en", "into en",
)
TO_SWAHILI_CUES = (
    "to swahili", "in swahili", "into swahili", "kwa kiswahili",
    "swahili please", "to sw", "in sw", "into sw",
)
# Bare verbs that mean "translate", used when no direction is given.
TRANSLATE_WORDS = ("translate", "tafsiri")

# Shown when someone asks to translate but there is no earlier answer in
# this session to translate (fresh session, one-shot CLI run, or the
# service restarted). Returned INSTEAD of falling through to retrieval:
# searching the knowledge base for the text "translate to en" returns
# unrelated chunks, and the model then invents an answer from them.
NOTHING_TO_TRANSLATE = {
    "sw": "Bado sina jibu la kutafsiri. Uliza swali lako kwanza, kisha niombe nitafsiri.",
    "en": "I don't have an answer to translate yet. Ask your question first, then ask me to translate it.",
}


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z']+", text.lower())


def detect_language(text: str) -> str:
    """Returns 'en' only when the text is overwhelmingly/purely English.
    Pure Swahili and mixed/code-switched text both return 'sw' — that's
    the policy: mixed input defaults to Swahili."""
    tokens = _tokenize(text)
    if not tokens:
        return "sw"

    en_hits = sum(1 for t in tokens if t in ENGLISH_MARKERS)
    sw_hits = sum(1 for t in tokens if t in SWAHILI_MARKERS)

    if en_hits > 0 and sw_hits == 0:
        return "en"
    return "sw"


def requested_translation_language(text: str, last_language: str | None) -> str | None:
    """Returns 'en' or 'sw' if this looks like a translation request, with
    which language it's asking FOR. Returns None otherwise. A bare
    "translate that" with no stated direction falls back to the opposite
    of the previous answer's language."""
    lowered = text.lower()
    # Match cues on word boundaries so "to en" doesn't fire inside
    # "to enter" / "to ensure", and "in sw" doesn't fire inside "in swollen".
    def has(cue: str) -> bool:
        return re.search(rf"(?<![a-z]){re.escape(cue)}(?![a-z])", lowered) is not None

    if any(has(c) for c in TO_ENGLISH_CUES):
        return "en"
    if any(has(c) for c in TO_SWAHILI_CUES):
        return "sw"
    if any(w in lowered for w in TRANSLATE_WORDS):
        # A language name wins over flipping, so typos in the rest of the
        # sentence ("translate rto english", "translate to kiswahili") work.
        names_en = has("english") or has("inglish") or has("kiingereza")
        names_sw = has("swahili") or has("kiswahili")
        if names_en and not names_sw:
            return "en"
        if names_sw and not names_en:
            return "sw"
        # No direction given: flip from the previous answer's language, or,
        # with no previous answer at all, default to English (the only
        # direction that can be asked for without a prior Swahili answer).
        if last_language:
            return "en" if last_language == "sw" else "sw"
        return "en"
    return None


# Namespace for deterministic chunk ids. The table's id column is a UUID, so
# each chunk gets uuid5(namespace, "<source>:<name>"). Re-running an ingest
# script then REPLACES the same chunks instead of duplicating them, and never
# touches chunks from other sources (e.g. your PDFs).
_CHUNK_NAMESPACE = uuid.UUID("6f1d3c52-0b7a-4c1e-9a55-3f2b8e7d4a10")


def stable_id(key: str) -> str:
    return str(uuid.uuid5(_CHUNK_NAMESPACE, key))


# --- direct answers from the own-written, clinician-reviewed chunks -----------
# When a question is very close to one of our own chunks, the answer is that
# chunk's text, in the user's language, exactly as written and reviewed. No LLM
# and no machine translation, so nothing can be invented or reversed in transit
# (real failures: a rash question became "broken neck" and "give ORS"; "do not
# drink alcohol" became "drink alcohol"). The LLM path stays as the fallback for
# everything else. The two JSON files must sit next to this file.
DIRECT_MAX_DISTANCE = float(os.getenv("DIRECT_MAX_DISTANCE", "0.42"))
# Chunks are used directly only once review_status == "reviewed" in BOTH the
# English and the Swahili file. For local testing of draft content set
# ALLOW_DRAFT_DIRECT=1. Never set it on anything real users can reach.
ALLOW_DRAFT_DIRECT = os.getenv("ALLOW_DRAFT_DIRECT", "0") == "1"
_OWN: dict | None = None


def _load_own() -> dict:
    global _OWN
    if _OWN is None:
        _OWN = {}
        base = os.path.dirname(os.path.abspath(__file__))
        for fname, lang in (("own_chunks.json", "en"), ("own_chunks_sw.json", "sw")):
            try:
                with open(os.path.join(base, fname), encoding="utf-8") as f:
                    data = json.load(f)
            except FileNotFoundError:
                continue
            for c in data:
                _OWN.setdefault(c.get("english_id", c["id"]), {})[lang] = c
    return _OWN


def _usable(chunk: dict) -> bool:
    return chunk.get("review_status") == "reviewed" or ALLOW_DRAFT_DIRECT


def direct_answer(candidates: list, user_language: str):
    """candidates: [(Document, distance)]. Returns {"sw","en","ids"} or None.
    Uses the closest own chunk, plus at most one more chunk on the SAME topic
    (e.g. the care advice and the 'see a health worker' advice for a rash),
    routine first and the go-now advice last. Returns None, so the normal path
    runs, when the closest match is not one of our chunks or is not reviewed."""
    own = _load_own()
    picked, seen, topic, first_dist = [], set(), None, 0.0
    for doc, dist in sorted(candidates, key=lambda t: float(t[1])):
        if float(dist) > DIRECT_MAX_DISTANCE:
            break
        eid = doc.metadata.get("english_id") or doc.metadata.get("id")
        pair = own.get(eid) if eid else None
        if pair is None:
            if not picked:
                return None          # closest match is MOH216 / a PDF: normal path
            continue
        if eid in seen:
            continue
        if "en" not in pair or "sw" not in pair or not (_usable(pair["en"]) and _usable(pair["sw"])):
            if not picked:
                return None          # not reviewed yet: normal path
            continue
        t = pair["en"].get("topic")
        if topic is None:
            topic = t
            first_dist = float(dist)
        elif t != topic or float(dist) > first_dist + 0.05:
            continue   # a second chunk must be on the same topic AND almost as close
        seen.add(eid)
        picked.append(pair)
        if len(picked) == 2:
            break
    if not picked:
        return None
    picked.sort(key=lambda p: p["en"].get("urgency") == "urgent")
    return {
        "sw": "\n\n".join(p["sw"]["text"] for p in picked),
        "en": "\n\n".join(p["en"]["text"] for p in picked),
        "ids": [p["en"]["id"] for p in picked],
    }


# --- retrieval --------------------------------------------------------------

def get_store():
    # CPU by default: BGE-M3 on the GPU takes ~2 GB of the 6 GB, and llama3.1
    # needs ~4.7 GB, so together Ollama starts pushing layers to the CPU and
    # every answer gets slower. One short query embeds fine on the CPU.
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": os.getenv("EMBEDDING_DEVICE", "cpu")},
    )
    engine = PGEngine.from_connection_string(url=DATABASE_URL, pool_pre_ping=True, pool_recycle=300)
    return PGVectorStore.create_sync(
        engine=engine,
        table_name=TABLE_NAME,
        embedding_service=embeddings,
    )


def update_profile(profile: dict, entities: dict) -> dict:
    """Facts the user has told us that should survive into follow-up turns
    ("it's been 4 hours" shouldn't forget she said she's 3 months pregnant).
    A new stage replaces the old one and clears stale gestation numbers."""
    merged = dict(profile)
    if "stage" in entities and entities["stage"] != merged.get("stage"):
        merged.pop("gestational_month", None)
        merged.pop("gestational_week", None)
    for key in ("stage", "gestational_month", "gestational_week"):
        if key in entities:
            merged[key] = entities[key]
    return merged


# If the closest chunk is farther than this (cosine distance, lower = closer),
# the question is treated as NOT covered by the knowledge base and the model
# is not asked to answer it. Observed failure without this: "is a bit of
# alcohol bad at 3 months?" retrieved the sex-during-pregnancy chunk (nothing
# closer existed) and the model answered THAT question, in Swahili.
# Unset = guard off. Calibrate it with `python query.py` (it prints the
# distances): pick a value between your in-scope and out-of-scope questions.
_md = os.getenv("RETRIEVAL_MAX_DISTANCE", "").strip()
RETRIEVAL_MAX_DISTANCE = float(_md) if _md else None

# Fixed text, not model output. Still gives the safety net for anyone who
# phrased a real symptom in a way retrieval did not match.
NO_INFO = {
    "sw": "Samahani, sina taarifa za kutosha kuhusu swali hilo kwenye vyanzo vyangu. Tafadhali muulize mkunga, daktari au mhudumu wa afya. Ukiwa na dalili yoyote ya hatari au unajisikia vibaya, nenda kliniki au hospitali iliyo karibu mara moja.",
    "en": "Sorry, I don't have enough information about that in my sources. Please ask a midwife, doctor or health worker. If you have any danger sign or feel unwell, go to your nearest clinic or hospital right away.",
}

# ---- Greetings / small talk ------------------------------------------------
# "hey", "habari", "asante" must not reach retrieval, the model or the risk
# scoring: retrieval finds some unrelated chunk, the model improvises (badly,
# in Swahili), and the dashboard gets a false HIGH-risk case. A message counts
# as small talk ONLY if EVERY word in it is a greeting/thanks/goodbye word, so
# "hello, I am bleeding" is never caught. HAVE A NATIVE SPEAKER REVIEW the
# Swahili wording.
_SW_SMALLTALK_WORDS = {
    "habari", "hujambo", "hamjambo", "mambo", "vipi", "niaje", "sasa", "shikamoo",
    "marahaba", "salama", "yako", "zako", "za", "asubuhi", "mchana", "jioni",
    "usiku", "leo", "asante", "sana", "kwaheri", "poa", "nzuri", "sijambo",
    "hodi", "karibu", "baadaye",
}
_EN_SMALLTALK_WORDS = {
    "hey", "hi", "hello", "hallo", "hullo", "hiya", "yo", "good", "morning",
    "afternoon", "evening", "night", "how", "are", "you", "u", "r", "doing",
    "today", "thanks", "thank", "bye", "goodbye", "ok", "okay", "cool", "fine",
    "please", "very", "much", "again", "see", "later", "there", "whats", "what's",
    "up", "sup", "well", "great",
}
_THANKS = {"asante", "thanks", "thank"}
_BYE = {"kwaheri", "bye", "goodbye", "baadaye", "later"}

SMALLTALK = {
    "greeting": {
        "sw": "Habari! Mimi ni ChungaMama, msaidizi wako wa afya ya uzazi. Uliza swali lolote kuhusu ujauzito, kujifungua au afya ya mtoto, nami nitakusaidia.",
        "en": "Hello! I'm ChungaMama, your maternal health assistant. Ask me anything about pregnancy, childbirth or your baby's health and I'll help.",
    },
    "thanks": {
        "sw": "Karibu sana! Ukiwa na swali jingine, uliza tu. Jitunze wewe na mtoto wako.",
        "en": "You're welcome! If you have another question, just ask. Take care of yourself and your baby.",
    },
    "bye": {
        "sw": "Kwaheri! Jitunze wewe na mtoto wako. Ukiwa na dalili yoyote ya hatari, nenda kliniki au hospitali mara moja.",
        "en": "Goodbye! Take care of yourself and your baby. If you have any danger sign, go to a clinic or hospital right away.",
    },
}


def smalltalk_kind(text: str):
    """Returns (kind, language) if the whole message is small talk, else None.
    kind is 'greeting', 'thanks' or 'bye'. Language is Swahili if any word is
    Swahili, otherwise English."""
    tokens = _tokenize(text)
    if not tokens or len(tokens) > 6:
        return None
    if not all(t in _SW_SMALLTALK_WORDS or t in _EN_SMALLTALK_WORDS for t in tokens):
        return None
    language = "sw" if any(t in _SW_SMALLTALK_WORDS for t in tokens) else "en"
    if any(t in _THANKS for t in tokens):
        return "thanks", language
    if any(t in _BYE for t in tokens):
        return "bye", language
    return "greeting", language


TRANSLATION_FAILED = {
    "sw": "Samahani, sikuweza kutafsiri jibu hilo kwa uhakika. Tafadhali uliza swali lako tena kwa Kiswahili. Ukijisikia vibaya, nenda kliniki au hospitali iliyo karibu mara moja.",
    "en": "Sorry, I couldn't translate that answer reliably. Please ask your question again in English. If you feel unwell, go to your nearest clinic or hospital right away.",
}

# Fixed, human-reviewed text appended to every high-risk answer, so the one
# instruction that matters does not depend on what the model wrote. HAVE A
# NATIVE SPEAKER / MIDWIFE REVIEW THE SWAHILI before real use. Kenya's
# emergency numbers are 999 and 112.
URGENT = {
    "sw": "MUHIMU: Hii inaweza kuwa dharura. Nenda kwenye kituo cha afya au hospitali iliyo karibu sasa hivi, au mwombe mtu akupeleke. Ukihitaji msaada wa haraka piga 999 au 112.",
    "en": "IMPORTANT: This could be an emergency. Go to the nearest health facility or hospital now, or ask someone to take you. If you need urgent help, call 999 or 112.",
}


MT_NOTICE = {
    "sw": "Kumbuka: jibu hili limetafsiriwa na kompyuta na linaweza kuwa na makosa. Ukiwa na shaka, muulize mhudumu wa afya.",
    "en": "Note: this answer was machine-translated and may contain mistakes. If in doubt, ask a health worker.",
}


def with_urgent(reply: str, language: str, risk_level: str) -> str:
    """Adds the fixed urgent line to high-risk answers (once)."""
    if risk_level != "high" or URGENT[language] in reply:
        return reply
    return f"{reply}\n\n{URGENT[language]}"


def _mt(text: str, target: str) -> str:
    from mt import translate_text  # lazy: loads the model on first use
    return translate_text(text, target)


def ensure_language(reply: str, target: str, mt=_mt) -> str:
    """Last line of defence on a freshly generated answer: if it came back in
    the wrong language (an English question answered in Swahili because the
    nearest source was Swahili), translate it. If translation also fails,
    return the original rather than nothing."""
    if detect_language(reply) == target:
        return reply
    try:
        out = mt(reply, target).strip()
    except Exception as e:  # model missing, out of memory, etc.
        print(f"[ensure_language] translation unavailable: {e}")
        return reply
    return out if out and detect_language(out) == target else reply


def question_for_model(question: str, user_language: str, mt=_mt) -> str:
    """What llama3.1 is shown as the question. For a Swahili question it gets
    the original AND a machine English translation next to it: llama3.1 reads
    Swahili unreliably (a real failure: "kama wiki mbili" -- about two WEEKS
    since the birth -- came back as "siku mbili", two DAYS). If translation is
    unavailable the original is used on its own."""
    if user_language != "sw":
        return question
    try:
        english = mt(question, "en").strip()
    except Exception as e:  # model missing, out of memory, etc.
        print(f"[question_for_model] translation unavailable: {e}")
        return question
    if not english or english.lower() == question.strip().lower():
        return question
    return f"{question}\n\n(English translation, may contain small errors: {english})"


def with_prior(model_question: str, prior_model_question: str | None) -> str:
    """Adds the previous question to what the model sees, so a follow-up like
    "She gave birth two weeks ago" still knows it is about bleeding. The model
    only ever sees one message otherwise (real test: the follow-up got an
    answer about birth planning and the baby)."""
    if not prior_model_question:
        return model_question
    prior = prior_model_question.strip()
    if len(prior) > 600:
        prior = prior[:600] + "..."
    return (
        f"{model_question}\n\n(Her earlier question in this conversation, for "
        f"context only; use it only if the new message is a follow-up to it: {prior})"
    )


def answer_in_user_language(reply_en: str, user_language: str, mt=_mt):
    """The model writes its answer in English (it is far better at English than
    Swahili: its direct Swahili answers came out garbled). For a Swahili
    question the English answer is translated with the dedicated MT model.

    Returns (shown_reply, shown_language, replies) where `replies` holds every
    version we have, so "say that in English" returns the original English
    answer instead of translating a translation. If translation fails, the
    English answer is shown rather than nothing (the caller adds the fixed
    Swahili urgent line for high-risk answers)."""
    if user_language != "sw":
        return reply_en, "en", {"en": reply_en}
    try:
        swahili = mt(reply_en, "sw").strip()
    except Exception as e:
        print(f"[answer_in_user_language] translation unavailable: {e}")
        swahili = ""
    if swahili and detect_language(swahili) == "sw":
        # Machine translation once reversed safety advice (alcohol). Until
        # reviewed Swahili text exists, say so. Set MT_NOTICE=0 to turn off.
        # HAVE A NATIVE SPEAKER REVIEW this wording.
        if os.getenv("MT_NOTICE", "1") != "0":
            swahili = f"{swahili}\n\n{MT_NOTICE['sw']}"
        return swahili, "sw", {"sw": swahili, "en": reply_en}
    # Translation failed: show what we have, filed under the language it is
    # actually in (the model can drift into Swahili), so a later "translate"
    # request starts from the right source.
    actual = detect_language(reply_en)
    return reply_en, actual, {actual: reply_en}


def translate_reply(history: dict, target: str, gen, risk_level: str = "low", mt=_mt):
    """Returns the previous answer in `target` language, or None if no
    attempt produced text actually in that language.

    Always translates the answer ALREADY GIVEN, never answers again:
    re-answering once produced the opposite advice ("still dangerous" in
    English, "not dangerous" in the Swahili re-answer). A dedicated
    translation model (mt.py) does the work. If it is unavailable, English
    can fall back to the LLM acting as translator; Swahili cannot (llama3.1
    produced nonsense), so it fails with a clear message instead.
    Every output is checked with detect_language() before it is accepted or
    cached. An earlier version cached an echoed, untranslated reply and
    returned it on every later request.
    `gen(system_prompt, user_message) -> str` is only used for that fallback."""
    replies = history["replies"]
    if target in replies:
        return replies[target]
    source = next(iter(replies.values()))

    candidates = []
    try:
        candidates.append(mt(source, target))
    except Exception as e:
        print(f"[translate_reply] MT unavailable: {e}")
        if target == "en":
            candidates.append(gen(build_translation_prompt("en"), source))

    for out in candidates:
        out = out.strip()
        if out and detect_language(out) == target:
            replies[target] = out
            return out
    return None


def _situation_instruction(profile: dict | None) -> str:
    if not profile:
        return ""
    stage = profile.get("stage")
    if stage == "pregnant":
        how_far = ""
        if "gestational_month" in profile:
            how_far = f", about {profile['gestational_month']} months along"
        elif "gestational_week" in profile:
            how_far = f", about {profile['gestational_week']} weeks along"
        return (
            f" The user has said she is currently pregnant{how_far}. The "
            "sources may also contain guidance for other situations (for "
            "example after giving birth). Use only the parts that apply to "
            "a woman who is still pregnant. Do NOT mention labour, delivery, "
            "giving birth, or the baby being born unless the user said that "
            "is happening."
        )
    if stage == "postpartum":
        return (
            " The user has said she has already given birth. Use only "
            "guidance that applies after birth."
        )
    return ""


def build_translation_prompt(target_language: str) -> str:
    """Translation is done on the ANSWER ALREADY GIVEN, not by answering the
    question again. Re-answering produced different medical advice from the
    first answer, and (because the question was still Swahili) often came
    back in Swahili anyway."""
    name = "English" if target_language == "en" else "Swahili"
    return (
        f"You are a careful translator. Translate the text the user sends "
        f"into {name}. Output ONLY the translation. Do not answer it, "
        "summarise it, or add anything: no new advice, symptoms, warnings or "
        "explanations. Keep every instruction and every urgency statement "
        "exactly as strong as in the original."
    )


def build_system_prompt(context: str, target_language: str, risk_level: str = "low",
                        profile: dict | None = None) -> str:
    if target_language == "en":
        language_instruction = "Respond in English."
        closing_reminder = (
            "\n\nIMPORTANT: Write your entire answer in English, even "
            "though the sources above are written in Swahili."
        )
    else:
        language_instruction = "Respond in Swahili."
        closing_reminder = "\n\nIMPORTANT: Write your entire answer in Swahili."

    # When classify() has flagged this as high risk, don't let the model
    # fall back on a generic "consult a provider" non-answer when the
    # sources actually name the danger signs — that was a real observed
    # failure (a headache question retrieved the correct emergency-signs
    # chunk, but the model ignored it and gave a content-free deflection).
    # A vague deflection is worse than useless here: it wastes the one
    # moment the knowledge base actually had the right warning to give.
    if risk_level == "high":
        urgency_instruction = (
            " This question may describe a pregnancy/postpartum danger "
            "sign. If the sources list danger signs relevant to the "
            "question, name them explicitly and tell the user to seek "
            "care at a clinic or hospital immediately — do not only say "
            "'consult a healthcare provider' without stating why or what "
            "to watch for."
        )
    else:
        urgency_instruction = ""

    # Added after a real observed failure: the model was attributing
    # symptoms the user never mentioned (e.g. "vaginal bleeding") to them,
    # just because the retrieved danger-signs chunk lists bleeding
    # alongside other signs — and, worse, inventing a specific diagnosis
    # ("placenta abruption") that appears NOWHERE in the knowledge base at
    # all. "Answer using only the sources" was not strong enough on its
    # own to stop this; it needed to be told explicitly not to assume the
    # user has a symptom they didn't state, and not to name any diagnosis
    # unless it's literally present in the sources.
    grounding_instruction = (
        " Only treat a symptom as something the user is experiencing if "
        "they actually said so in their question — do not assume they "
        "have a symptom just because it's listed in the sources alongside "
        "others. When listing danger signs from the sources, present them "
        "as things to watch for in general, not as things the user has "
        "reported. Never name a specific medical diagnosis (e.g. a named "
        "condition or complication) unless that exact diagnosis appears in "
        "the sources below — if the sources only list symptoms, stick to "
        "symptoms and do not guess at an underlying cause."
        # Added after real failures: asked about a painkiller, the model said
        # "yes, it is dangerous" with no source for it; asked about alcohol
        # (not in the sources then), it answered a different question.
        " Answer exactly the question that was asked. If the sources do not "
        "address it, say so plainly and tell the user to ask a midwife, "
        "doctor or pharmacist; do not answer a different question from the "
        "nearest source. Never say that a specific medicine, dose or "
        "substance is safe or unsafe unless the sources say so."
        # Real test: "my wife has been bleeding for two weeks" -> the model
        # answered about the baby. Questions are often about someone else.
        " Write short, plain sentences that will be machine-translated. State "
        "advice directly and positively (for example 'Stop drinking alcohol "
        "completely.' or 'Go to the clinic today.'); avoid double negatives and "
        "phrases such as 'it is better to', 'it is reasonable to' or 'it is "
        "advisable'. A real failure: 'it is best not to drink alcohol' came out "
        "of translation as 'it is better to drink alcohol'."
        " The question may be about another person (for example 'my wife' "
        "or 'my sister'); answer about that person, and if the question "
        "is a follow-up, answer it in light of the earlier question given."
    )

    return (
        "You are a Swahili/English maternal health assistant. Answer the "
        "question using ONLY the information in the provided sources below. "
        "If the sources don't contain enough information to answer "
        "confidently, say so rather than guessing. "
        f"{language_instruction} Keep the answer short and simple, suitable "
        f"for someone with limited reading ability.{grounding_instruction}"
        f"{_situation_instruction(profile)}"
        f"{urgency_instruction}\n\n"
        f"SOURCES:\n{context}"
        f"{closing_reminder}"
    )


def generate_stream(system_prompt: str, user_question: str):
    """For the CLI: yields text chunks as they arrive, so query.py can
    print tokens live. stream=True is what distinguishes "slow / cold
    model load" from "actually hung" — see query.py for why that matters."""
    stream = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_question},
        ],
        stream=True,
    )
    for chunk in stream:
        yield chunk["message"]["content"]


def generate_text(system_prompt: str, user_question: str) -> str:
    """For the API: blocks and returns the full answer as one string —
    an HTTP JSON response can't be half-streamed the way a terminal can,
    and the backend's assistant.py proxy expects one `reply` field."""
    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_question},
        ],
        stream=False,
        options={"num_predict": int(os.getenv("OLLAMA_NUM_PREDICT", "320"))},
    )
    return response["message"]["content"]


# --- classification (intent / entities / risk_level / escalate) ------------
# Rule-based on purpose, not a placeholder to feel embarrassed about: it
# reuses the intent/priority tags you already hand-curated in
# moh216_chunks.json, so it's as accurate as your source data and fully
# explainable in a defense ("the top retrieved chunk is tagged
# EMERGENCY_SIGNS, so risk_level is high") rather than a black box. This
# function is the seam — swap its body for a trained classifier later and
# nothing outside this function has to change, because the shape of what
# it returns (the {intent, entities, risk_level, escalate} contract) stays
# the same either way.

# Any single one of these, anywhere in the question, overrides whatever
# the retrieved chunks suggest — a disclosure of self-harm risk is an
# escalation regardless of what topic the retrieval system thinks this is.
SELF_HARM_MARKERS = (
    "kujiua", "kujidhuru", "nimechoka kuishi", "sitaki kuishi",
    "suicide", "kill myself", "end my life", "hurt myself",
    "harm myself", "don't want to live", "do not want to live",
)

# Maps a chunk's `intent` tag (from moh216_chunks.json) to a risk level.
# EMERGENCY_SIGNS and MENTAL_HEALTH_DISTRESS are the two categories in the
# current dataset where silence or a wrong answer is actually dangerous;
# everything else is informational.
INTENT_RISK_MAP = {
    "EMERGENCY_SIGNS": "high",
    "MENTAL_HEALTH_DISTRESS": "medium",
    "BIRTH_PLAN": "low",
    "GENERAL_PRENATAL": "low",
    "NUTRITION": "low",
    "VACCINATION_SCHED": "low",
    # Added with the own-written content (own_chunks.json). EMERGENCY_SIGNS is
    # capped at "medium" in classify(): the nearest chunk being about danger
    # signs does NOT mean this user has one.
    "GENERAL_POSTNATAL": "low",
    "CHILD_HEALTH": "low",
}

# Very small, deliberately named entity extractors — not a general NER
# model, just the handful of fields that matter for a maternal-health
# assistant and that a regex can reliably catch: how far along the
# pregnancy is, and which symptoms were actually mentioned.
# Number can come before or after the unit in real speech/typing:
# "miezi 3", "3 months", "mimba ya miezi 3", "mwezi wa 3", "wiki 20", "20 weeks".
_WEEK_RE = re.compile(
    r"\b(?:wiki|weeks?)\s*(?:ya\s*|wa\s*)?(\d{1,2})\b|\b(\d{1,2})\s*(?:wiki|weeks?)\b",
    re.IGNORECASE,
)
_MONTH_RE = re.compile(
    r"\b(?:miezi|mwezi|months?)\s*(?:ya\s*|wa\s*)?(\d{1,2})\b|\b(\d{1,2})\s*(?:miezi|mwezi|months?)\b",
    re.IGNORECASE,
)

# Which situation the user is in. This matters because the knowledge base
# holds guidance for several (pregnancy, after birth) and retrieval can rank
# the wrong one first. A real observed failure: "I'm 3 months pregnant and
# have a bad headache" retrieved the POSTPARTUM danger signs first, and the
# model told her to go to the clinic "to give birth".
PREGNANT_MARKERS = ("mimba", "mjamzito", "ujauzito", "pregnant", "pregnancy")
POSTPARTUM_MARKERS = (
    "nimejifungua", "nilijifungua", "baada ya kujifungua", "after giving birth",
    "after birth", "gave birth", "postpartum", "have given birth",
    # Third person ("my wife ...") and "since she gave birth" forms, seen in a
    # real test: "Imekuwa wiki mbili kutoka ajifungue. Alikuwa hospitali
    # akajifungua ..." was not recognised as after-birth.
    "amejifungua", "alijifungua", "akajifungua", "tangu ajifungue",
    "kutoka ajifungue", "tangu nijifungue", "kutoka nijifungue",
    "after delivery", "since delivery", "has delivered", "just delivered",
    "she delivered", "i delivered",
)

# Danger signs that must be flagged HIGH from the wording alone, because the
# nearest-chunk search can miss them when the message is short or does not say
# "pregnant" / "after birth" (real test: "my wife has been bleeding for two
# weeks" got "ask a pharmacist" and no urgent line). These are all danger
# signs in the MOH source. Bleeding is matched on the symptom, but not in the
# phrases where "damu" (blood) means something else (blood pressure, blood
# group, blood test, anaemia). HAVE A MIDWIFE REVIEW THIS LIST, and a native
# speaker review the Swahili phrases.
_NOT_BLEEDING = re.compile(
    r"shinikizo\s+(?:\w+\s+)?la\s+damu|kikundi\s+(?:\w+\s+)?cha\s+damu|vipimo?\s+(?:\w+\s+)?vya\s+damu|"
    r"kipimo\s+(?:\w+\s+)?cha\s+damu|upungufu\s+(?:\w+\s+)?wa\s+damu|sukari\s+(?:\w+\s+)?ya\s+damu|"
    r"blood\s+(?:pressure|group|test|sugar|type)|kuchangia\s+damu|donate\s+blood",
    re.IGNORECASE,
)
_BLEEDING = re.compile(
    r"\bdamu\b|\bbleed\w*|\bhaemorrhag\w*|\bhemorrhag\w*|\bkuvuja\b|\bakivuja\b|\bnavuja\b",
    re.IGNORECASE,
)
_CONVULSIONS = re.compile(r"\bkifafa\b|\bdegedege\b|\bconvuls\w*|\bseizure\w*|\bfitting\b", re.IGNORECASE)
_REDUCED_MOVEMENT = re.compile(
    r"(?:not|n't|never|stopped|stop|no|less|reduced|without)\s+(?:been\s+)?"
    r"(?:moving|moved|kicking|kicked|movement|movements)|"
    r"\b(?:hasn't|hasnt|has\s+not|have\s+not|haven't)\s+(?:felt\s+)?(?:moved|moving|kicked)|"
    r"\b(?:baby|baby's|babys)\s+(?:did|does|do)(?:\s*not|n't|nt)\s+(?:move|kick)|"
    r"\bhasogei\b|\bhasogea\b|\bhajisogezi\b|\bhajisogeza\b|\bhachezi\b|"
    r"ameacha\s+kusogea|ameacha\s+kucheza|kupungua\s+kwa\s+msogeo",
    re.IGNORECASE,
)

# More danger signs, all matched on the user's OWN words. HAVE A MIDWIFE REVIEW
# THIS LIST and a native speaker review the Swahili phrases. Nothing here looks
# at which chunk was retrieved.
_SEVERE_HEADACHE = re.compile(
    r"(?:severe|terrible|bad|worst|strong|splitting|sudden)\s+(?:\w+\s+)?headache|"
    r"headache\s+(?:that\s+)?(?:won'?t\s+go|is\s+(?:severe|terrible|very\s+bad))|"
    r"maumivu\s+makali\s+ya\s+kichwa|kichwa\s+(?:kinauma|kinaniuma)\s+sana|kichwa\s+kikali",
    re.IGNORECASE)
_VISION = re.compile(
    r"blurr?(?:y|ed)\s+vision|vision\s+(?:is\s+)?blurr?\w*|seeing\s+(?:spots|flashing|double)|"
    r"kuona\s+(?:vibaya|ukungu|giza|mara\s+mbili)|macho\s+(?:yanaona\s+ukungu|kutoona|kuwa\s+na\s+ukungu)",
    re.IGNORECASE)
_WATERS = re.compile(
    r"waters?\s+(?:have\s+|has\s+)?(?:broke\w*|breaking)|(?:fluid|water)\s+(?:is\s+)?leak\w*|leak\w*\s+(?:fluid|water)|"
    r"maji\s+(?:yamevunjika|yanatoka|yamepasuka|yamevuja)|chupa\s+(?:imepasuka|imevunjika)",
    re.IGNORECASE)
_BREATHING = re.compile(
    r"(?:difficult\w*|trouble|hard|struggl\w*)\s+(?:in\s+)?breath\w*|can'?t\s+breathe|cannot\s+breathe|"
    r"short(?:ness)?\s+of\s+breath|chest\s+indrawing|kushindwa\s+kupumua|kupumua\s+kwa\s+shida|"
    r"anapumua\s+kwa\s+shida|napumua\s+kwa\s+shida|anashindwa\s+kupumua|nashindwa\s+kupumua",
    re.IGNORECASE)
_UNCONSCIOUS = re.compile(
    r"\bfaint(?:ed|ing)\b|unconscious|unresponsive|passed\s+out|kuzimia|amezimia|nimezimia|hajitambui|"
    r"kupoteza\s+fahamu|amepoteza\s+fahamu",
    re.IGNORECASE)
_SEVERE_ABDOMEN = re.compile(
    r"severe\s+(?:abdominal|stomach|belly|tummy)\s+pain|(?:abdominal|stomach|belly)\s+pain\s+(?:is\s+)?(?:severe|unbearable)|"
    r"maumivu\s+makali\s+(?:ya|ndani\s+ya)\s+tumbo|tumbo\s+linauma\s+sana",
    re.IGNORECASE)
# A child who cannot feed/drink is a WHO danger sign, but "I do not drink
# alcohol" must not match, so this one only counts when a child is mentioned.
_CHILD_CONTEXT = re.compile(
    r"\b(?:baby|babies|child|children|kid|infant|newborn|toddler|daughter|son|mtoto|watoto|mwanangu|kichanga|binti)\b",
    re.IGNORECASE)
_CANNOT_FEED = re.compile(
    r"(?:won'?t|can'?t|cannot|unable\s+to|refus\w+\s+to|stopped)\s+(?:be\s+)?(?:drink|feed|breastfeed|suck|nurse)\b|"
    r"vomit\w*\s+everything|anatapika\s+kila\s+kitu|anakataa\s+kunyonya|hanyonyi|ameacha\s+kunyonya|hawezi\s+kunyonya",
    re.IGNORECASE)

# "damu"/"bleed" on skin is not a danger sign for this assistant: a scratched
# rash that bleeds (a real test, 4-month-old) flagged HIGH. Dropped only when
# the message talks about skin AND says nothing about pregnancy, birth or the
# vagina.
_SKIN_CONTEXT = re.compile(
    r"\b(?:rash(?:es)?|scratch\w*|scrap\w*|itch\w*|skin|eczema|wound|cut|pimple\w*|nosebleed|nose|"
    r"ngozi|kujikuna|anajikuna|alijikuna|akijikuna|upele|kidonda|vidonda|pua)\b|rushes",
    re.IGNORECASE)
_OB_CONTEXT_EXTRA = re.compile(r"\bvagin\w*|\bukeni\b|\buke\b|\bperiod\b|\blabour\b|\blabor\b|\buchungu\s+wa\s+kujifungua", re.IGNORECASE)


def _is_followup(text: str) -> bool:
    return len(_tokenize(text)) <= FOLLOWUP_MAX_TOKENS


def red_flags(text: str) -> list[str]:
    """Danger signs named in the wording itself (see above). `text` is the
    user's message, never retrieved content."""
    flags = []
    lowered = text.lower()
    ob = (any(m in lowered for m in PREGNANT_MARKERS) or any(m in lowered for m in POSTPARTUM_MARKERS)
          or _OB_CONTEXT_EXTRA.search(text) is not None)
    if _BLEEDING.search(_NOT_BLEEDING.sub(" ", text)):
        if not (_SKIN_CONTEXT.search(text) and not ob):
            flags.append("bleeding")
    if _CONVULSIONS.search(text):
        flags.append("convulsions")
    if _REDUCED_MOVEMENT.search(text):
        flags.append("reduced_fetal_movement")
    if _SEVERE_HEADACHE.search(text):
        flags.append("severe_headache")
    if _VISION.search(text):
        flags.append("vision_changes")
    if _WATERS.search(text):
        flags.append("waters_breaking")
    if _BREATHING.search(text):
        flags.append("difficulty_breathing")
    if _UNCONSCIOUS.search(text):
        flags.append("fainting_unconscious")
    if _SEVERE_ABDOMEN.search(text):
        flags.append("severe_abdominal_pain")
    if _CHILD_CONTEXT.search(text) and _CANNOT_FEED.search(text):
        flags.append("child_cannot_feed")
    return flags

SYMPTOM_KEYWORDS = {
    "kichwa": "headache", "headache": "headache",
    "damu": "bleeding", "bleeding": "bleeding",
    "homa": "fever", "fever": "fever",
    "tumbo": "abdominal_pain", "abdominal": "abdominal_pain",
    "miguu": "leg_pain", "leg": "leg_pain",
    "kifafa": "convulsions", "convulsions": "convulsions", "seizure": "convulsions",
    "uvimbe": "swelling", "swelling": "swelling",
    "msogeo": "reduced_fetal_movement", "movement": "reduced_fetal_movement",
}


def extract_entities(text: str) -> dict:
    lowered = text.lower()
    entities: dict = {}

    week_match = _WEEK_RE.search(lowered)
    if week_match:
        week = int(week_match.group(1) or week_match.group(2))
        if 1 <= week <= 42:
            entities["gestational_week"] = week

    month_match = _MONTH_RE.search(lowered)
    if month_match:
        month = int(month_match.group(1) or month_match.group(2))
        if 1 <= month <= 9:
            entities["gestational_month"] = month

    if any(m in lowered for m in POSTPARTUM_MARKERS):
        entities["stage"] = "postpartum"
    elif any(m in lowered for m in PREGNANT_MARKERS):
        entities["stage"] = "pregnant"

    symptoms = sorted({
        label for keyword, label in SYMPTOM_KEYWORDS.items() if keyword in lowered
    })
    if symptoms:
        entities["symptoms"] = symptoms

    return entities


_RISK_RANK = {"low": 0, "medium": 1, "high": 2}


def classify(question: str, retrieved_docs: list, prior_question: str | None = None) -> dict:
    """retrieved_docs is the list of langchain Documents returned by
    similarity_search — same objects used to build the prompt context.

    risk_level is the HIGHEST risk among ALL retrieved docs, not just the
    top-ranked one. Using only doc #1 was a real bug: a "terrible headache"
    question correctly retrieved the EMERGENCY_SIGNS chunk (severe headache
    is a listed pregnancy danger sign) but ranked it 3rd behind a mental-
    health chunk, so risk_level came back "medium" instead of "high". A
    safety classifier should err toward whichever retrieved source is most
    concerning, not whichever one the embedding model liked best."""
    entities = extract_entities(question)

    top_intent = retrieved_docs[0].metadata.get("intent") if retrieved_docs else None

    # What was retrieved can raise the risk to "medium" at most: the nearest
    # chunk being about danger signs does not mean THIS user has one. Before
    # this, any EMERGENCY_SIGNS chunk among the candidates made the reply HIGH,
    # which put the urgent line on greetings, an alcohol question and a rash
    # question and created false dashboard escalations. HIGH now comes only from
    # the user's own words (self-harm markers and red_flags below).
    risk_level = "low"
    for doc in retrieved_docs:
        doc_risk = INTENT_RISK_MAP.get(doc.metadata.get("intent"), "low")
        if doc_risk == "high":
            doc_risk = "medium"
        if _RISK_RANK[doc_risk] > _RISK_RANK[risk_level]:
            risk_level = doc_risk
    escalate = False

    lowered = question.lower()
    if any(marker in lowered for marker in SELF_HARM_MARKERS):
        risk_level = "high"
        escalate = True
        top_intent = top_intent or "MENTAL_HEALTH_DISTRESS"

    # Danger signs in the wording itself. The previous message counts only for a
    # short follow-up like "it's been 4 hours", so one bleeding message does not
    # keep every later message HIGH.
    text = question
    if prior_question and _is_followup(question):
        text = f"{prior_question} {question}"
    flags = red_flags(text)
    if flags:
        risk_level = "high"
        escalate = True
        top_intent = top_intent if top_intent not in (None, "UNKNOWN") else "EMERGENCY_SIGNS"
        entities.setdefault("symptoms", [])
        for f in flags:
            if f not in entities["symptoms"]:
                entities["symptoms"].append(f)

    return {
        "intent": top_intent or "UNKNOWN",
        "entities": entities,
        "risk_level": risk_level,
        "escalate": escalate,
    }


# --- the shared retrieval+classification step -------------------------------

def retrieve(store, question: str, prior_question: str | None = None) -> dict:
    """Runs retrieval and classification only — no generation. Returns
    everything both query.py and service.py need to then call
    generate_stream/generate_text with the right prompt.

    prior_question, when given, is folded into the SEARCH query (not into
    classification/entities — those stay scoped to the current message).
    This matters for a real observed gap: a vague follow-up like "it has
    been 4 hours, do I still need to go to hospital?" shares no words with
    "terrible headache", so on its own it can retrieve something unrelated
    and silently let risk_level drop back to low on what is still the same
    danger-sign conversation. Searching on both questions together keeps
    the original symptom in view for the follow-up."""
    use_prior = bool(prior_question) and _is_followup(question)
    search_query = f"{prior_question} {question}" if use_prior else question
    candidates = store.similarity_search_with_score(search_query, k=CANDIDATE_K)
    scored = candidates[:TOP_K]
    # The index holds an English and a Swahili copy of every own chunk. For the
    # model (which answers in English) keep only one copy, and drop chunks much
    # farther than the best match: a loosely related third chunk (diarrhoea, for
    # a rash question) is where the model's invented advice came from.
    seen_ids = set()
    scored = []
    for doc, dist in candidates:
        eid = doc.metadata.get("english_id")
        if eid:
            if eid in seen_ids or doc.metadata.get("language") == "sw":
                continue
            seen_ids.add(eid)
        scored.append((doc, dist))
    if scored:
        best = float(scored[0][1])
        scored = [(d, x) for d, x in scored if float(x) <= best + 0.08]
    scored = scored[:TOP_K]
    results = [doc for doc, _ in scored]
    distances = [round(float(dist), 3) for _, dist in scored]

    # Risk comes from curated, intent-tagged chunks only (see CANDIDATE_K).
    risk_cutoff = RETRIEVAL_MAX_DISTANCE if RETRIEVAL_MAX_DISTANCE is not None else RISK_MAX_DISTANCE
    curated = [doc for doc, dist in candidates
               if doc.metadata.get("intent") and float(dist) <= risk_cutoff][:TOP_K]

    # Not covered by the knowledge base: nothing close enough. A self-harm
    # statement is never treated as "not covered".
    covered = bool(results)  # an empty knowledge base is "not covered" too
    if RETRIEVAL_MAX_DISTANCE is not None and distances:
        covered = min(distances) <= RETRIEVAL_MAX_DISTANCE
    if not covered and not any(m in question.lower() for m in SELF_HARM_MARKERS):
        return {
            "results": [],
            "context": "",
            "distances": distances,
            "candidates": candidates,
            "covered": False,
            "classification": classify(question, [], prior_question),
        }

    context = "\n\n".join(
        f"Source: {doc.metadata['source']} — {doc.metadata['heading']}\n{doc.page_content}"
        for doc in results
    )

    classification = classify(question, curated, prior_question)

    return {
        "results": results,
        "context": context,
        "distances": distances,
        "candidates": candidates,
        "covered": True,
        "classification": classification,
    }
