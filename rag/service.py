"""
The actual network boundary: exposes POST /chat so
backend/app/routers/assistant.py can call this exactly like it would call
any other ASSISTANT_SERVICE_URL, fulfilling the contract from
HANDOVER.md: {messages} -> {intent, entities, risk_level, reply, escalate}.

This is Phase 0 of the project plan: wrap the cheap implementation behind
the real contract NOW, so the backend never has to change again no matter
what gets swapped behind this line later (embedding model, classifier,
LLM, ASR, TTS).

Run with:
    uvicorn service:app --host 0.0.0.0 --port 9000

Then point backend/.env's ASSISTANT_SERVICE_URL at
http://localhost:9000/chat (its default already matches).
"""
import os
import shutil
import tempfile

from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from pydantic import BaseModel

from rag_core import (
    NO_INFO,
    NOTHING_TO_TRANSLATE,
    SMALLTALK,
    TRANSLATION_FAILED,
    URGENT,
    answer_in_user_language,
    build_system_prompt,
    detect_language,
    direct_answer,
    ensure_language,
    generate_text,
    get_store,
    question_for_model,
    requested_translation_language,
    retrieve,
    smalltalk_kind,
    translate_reply,
    with_urgent,
    update_profile,
    with_prior,
)

app = FastAPI(title="ChungaMama assistant service")

# In-memory session history, keyed by whatever the caller sends as
# `session_id`. This is intentionally the simplest possible thing that
# lets translation follow-ups ("say that in English") work across two
# HTTP calls — it is NOT persisted and resets on restart. If the backend
# needs this to survive restarts or scale across multiple instances later,
# swap this dict for a Redis/DB-backed store; nothing else in this file
# needs to change, because everything reads/writes through
# `_session_history(session_id)`.
_HISTORY: dict[str, dict] = {}


def _session_history(session_id: str) -> dict:
    return _HISTORY.setdefault(session_id, {})


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[Message]
    session_id: str = "default"


class ChatResponse(BaseModel):
    intent: str
    entities: dict
    risk_level: str
    reply: str
    escalate: bool
    # Language of `reply` ('sw' or 'en'): the frontend uses it to pick the
    # voice for the Listen button. Extra field; the backend passes it through.
    language: str = "sw"


@app.on_event("startup")
def _load_store():
    # Loaded once at startup, not per-request — embedding model + DB
    # connection setup is expensive enough that doing it per-request would
    # make every single chat call slow.
    global _store
    _store = get_store()
    # Warm MT + LLM in background so first Swahili chat is not cold.
    import threading
    def _warm():
        try:
            from mt import translate_text
            translate_text("Habari, karibu.", "en")
        except Exception as e:
            print("warm MT failed:", e, flush=True)
        try:
            import ollama
            ollama.chat(model=os.getenv("OLLAMA_MODEL", "llama3.2"),
                        messages=[{"role": "user", "content": "hi"}],
                        options={"num_predict": 1}, keep_alive="24h")
        except Exception as e:
            print("warm ollama failed:", e, flush=True)
        # Voice both ways: cold ASR load + first decode and cold Swahili TTS
        # each took ~1 min, which reads as "voice is not working". Warm them
        # here so the first mic tap / Listen press is the fast path.
        try:
            from asr import warmup as asr_warmup
            asr_warmup()
            print("warm asr done", flush=True)
        except Exception as e:
            print("warm asr failed:", e, flush=True)
        try:
            from tts import synthesize
            synthesize("Habari.", "sw")
            print("warm tts done", flush=True)
        except Exception as e:
            print("warm tts failed:", e, flush=True)
        print("warmup done", flush=True)
    threading.Thread(target=_warm, daemon=True).start()


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    # Only the latest user message is treated as "the question" — matches
    # query.py's one-question-at-a-time model. If the backend starts
    # sending full multi-turn message lists, this is the one place that
    # would need to grow to actually read prior turns instead of just the
    # last one.
    question = request.messages[-1].content
    history = _session_history(request.session_id)

    translation_target = requested_translation_language(
        question, history.get("last_language")
    )
    if translation_target:
        replies = history.get("replies")
        if not replies:
            # Nothing to translate. Do NOT fall through to retrieval:
            # searching for "translate to en" returns unrelated chunks and
            # the model makes something up from them.
            return ChatResponse(
                intent="UNKNOWN", entities={}, risk_level="low", escalate=False,
                reply=NOTHING_TO_TRANSLATE[translation_target],
                language=translation_target,
            )
        prior = history.get("classification", {})
        reply = translate_reply(
            history, translation_target, generate_text, prior.get("risk_level", "low")
        )
        if reply is None:
            reply = TRANSLATION_FAILED[translation_target]
        else:
            history["last_language"] = translation_target
        classification = dict(history.get("classification", {
            "intent": "UNKNOWN", "entities": {}, "risk_level": "low", "escalate": False,
        }))
        # Keep the risk level, but never re-escalate: the original answer
        # already created the escalation, and the backend creates a new
        # Escalation row every time it sees escalate=true.
        classification["escalate"] = False
        if reply not in (TRANSLATION_FAILED["sw"], TRANSLATION_FAILED["en"]):
            reply = with_urgent(reply, translation_target, classification["risk_level"])
        spoken_language = (
            translation_target
            if reply not in (TRANSLATION_FAILED["sw"], TRANSLATION_FAILED["en"])
            else ("sw" if reply == TRANSLATION_FAILED["sw"] else "en")
        )
        return ChatResponse(reply=reply, language=spoken_language, **classification)

    # Greetings / thanks / goodbye: fixed friendly reply. Skips retrieval, the
    # model and risk scoring, so "hey" is never a dashboard case.
    talk = smalltalk_kind(question)
    if talk:
        kind, language = talk
        reply = SMALLTALK[kind][language]
        if not history.get("replies"):
            # Only when there is no earlier answer, so a later "say that in
            # English" works on this reply without overwriting a real answer.
            history["last_language"] = language
            history["replies"] = dict(SMALLTALK[kind])
            history["classification"] = {
                "intent": "SMALLTALK", "entities": {}, "risk_level": "low", "escalate": False,
            }
        return ChatResponse(
            intent="SMALLTALK", entities={}, risk_level="low", escalate=False, reply=reply,
            language=language,
        )

    user_language = detect_language(question)
    retrieved = retrieve(_store, question, prior_question=history.get("question"))
    classification = retrieved["classification"]

    # Remember what she told us (pregnant, how far along) so follow-ups like
    # "it's been 4 hours" still know it, and tell the model, so sources about
    # other situations (e.g. after birth) are not applied to her.
    profile = update_profile(history.get("profile", {}), classification["entities"])

    direct = direct_answer(retrieved["candidates"], user_language) if retrieved["covered"] else None

    if direct:
        # A close match to one of our own reviewed chunks: serve its text as
        # written, in her language. No model, no machine translation.
        target_language = user_language
        reply = direct[target_language]
        replies = {"sw": direct["sw"], "en": direct["en"]}
    elif not retrieved["covered"]:
        # Nothing in the knowledge base is close enough. Say so (fixed text)
        # instead of letting the model answer from the nearest unrelated chunk.
        target_language = user_language
        reply = NO_INFO[target_language]
        replies = {target_language: reply}
    else:
        # The model answers in ENGLISH, always (its Swahili is unreliable);
        # a Swahili question gets that answer translated by the MT model.
        system_prompt = build_system_prompt(
            retrieved["context"], "en", classification["risk_level"], profile
        )
        model_question = question_for_model(question, user_language)
        reply_en = ensure_language(
            generate_text(
                system_prompt, with_prior(model_question, history.get("model_question"))
            ),
            "en",
        )
        history["model_question"] = model_question
        reply, target_language, replies = answer_in_user_language(reply_en, user_language)

    history["context"] = retrieved["context"]
    history["question"] = question
    history["last_language"] = target_language
    history["classification"] = classification
    history["profile"] = profile
    history["replies"] = replies  # stored WITHOUT the urgent line

    # Also when nothing in the sources matched: a danger sign in her wording
    # (e.g. bleeding) still gets the fixed urgent line.
    shown = with_urgent(reply, target_language, classification["risk_level"])
    # Swahili question but translation failed: she got the English answer, so
    # still give her the urgent instruction in Swahili.
    if (retrieved["covered"] and classification["risk_level"] == "high"
            and user_language != target_language):
        shown = f"{shown}\n\n{URGENT[user_language]}"
    return ChatResponse(reply=shown, language=target_language, **classification)


class TranscribeResponse(BaseModel):
    text: str


@app.post("/transcribe", response_model=TranscribeResponse)
def transcribe_audio(audio: UploadFile = File(...), language: str = Form("sw")) -> TranscribeResponse:
    """Audio in, text out. Deliberately does NOT answer the question: the
    frontend puts the transcript in the input box so the person can check
    and correct it before sending. For a medical assistant, a mis-heard word
    silently turning into advice is the worse failure."""
    from asr import transcribe  # lazy: keeps chat startup fast, see asr.py

    suffix = os.path.splitext(audio.filename or "")[1] or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(audio.file, tmp)
        path = tmp.name
    try:
        return TranscribeResponse(text=transcribe(path, language))
    except Exception as e:
        raise HTTPException(500, f"Transcription failed: {e}")
    finally:
        os.remove(path)


class SpeakRequest(BaseModel):
    text: str
    language: str = "sw"


@app.post("/speak")
def speak_text(request: SpeakRequest) -> Response:
    """Text in, audio out (see tts.py for the engines). The text is what is
    already on her screen; nothing new is generated here."""
    from tts import synthesize  # lazy, like asr: keeps chat startup fast

    try:
        audio, media_type = synthesize(request.text, request.language)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, f"Speech failed: {e}")
    return Response(content=audio, media_type=media_type)


@app.get("/health")
def health():
    return {"status": "ok"}
