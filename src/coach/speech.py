import io
import re
import threading
import wave

import numpy as np

from coach.llm_client import groq_client
from config.settings import settings

# Whisper transcribes jargon much better when told what to expect
STT_PROMPT = (
    "Technical interview for a Senior AI Engineer. Terms: RAG, MCP, A2A, LLM, LangChain, "
    "LangGraph, AWS Strands, Bedrock, AgentCore, embeddings, vector database, reranking, "
    "cross-encoder, guardrails, evals, LLM-as-judge, observability, LangSmith, Langfuse, "
    "Ubisoft, Test Genie, Dump Analyst, Jira, Xray, Confluence, Perforce, TeamCity."
)

# Whisper sometimes "hears" these in silence or noise
HALLUCINATIONS = {"thank you.", "thanks for watching.", "you", "bye.", "thank you for watching."}


def _field(segment, name: str, default: float) -> float:
    value = segment.get(name) if isinstance(segment, dict) else getattr(segment, name, None)
    return default if value is None else float(value)


def transcribe(audio_bytes: bytes, filename: str = "answer.webm") -> str:
    """
    Speech-to-text with Groq Whisper.

    Whisper "hallucinates" plausible words on noise, music or very short
    clips. verbose_json gives a confidence per segment, so we drop
    segments that are probably not speech (high no_speech_prob) or
    that Whisper itself is unsure about (low avg_logprob).
    """

    result = groq_client().audio.transcriptions.create(
        file=(filename, audio_bytes),
        model=settings.stt_model,
        language="en",
        prompt=STT_PROMPT,
        temperature=0.0,
        response_format="verbose_json",
    )

    segments = getattr(result, "segments", None) or []

    if segments:
        kept = [
            (s.get("text") if isinstance(s, dict) else s.text).strip()
            for s in segments
            if _field(s, "no_speech_prob", 0.0) < 0.5 and _field(s, "avg_logprob", 0.0) > -1.0
        ]
        text = " ".join(t for t in kept if t)
    else:
        text = (result.text or "").strip()

    return "" if text.lower().strip() in HALLUCINATIONS else text


def split_sentences(text: str) -> list[str]:
    """
    Split a reply into speakable pieces so the first sentence
    can be played while the next one is being synthesised.
    Very short sentences are merged to avoid choppy audio.
    """

    raw = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]

    pieces: list[str] = []

    for sentence in raw:
        if pieces and len(pieces[-1]) < 40 and len(pieces[-1]) + len(sentence) < 80:
            pieces[-1] = f"{pieces[-1]} {sentence}"
        else:
            pieces.append(sentence)

    return pieces


def _to_wav(samples: np.ndarray, sample_rate: int) -> bytes:

    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)

    buffer = io.BytesIO()

    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())

    return buffer.getvalue()


class Speaker:
    """
    Text-to-speech with an engine fallback chain:

    1. Groq Orpheus  - most human-like, fast (cloud, needs terms accepted once)
    2. Kokoro (local) - free and offline, slower on CPU
    """

    ORPHEUS_VOICES = {"female": "hannah", "male": "troy"}
    KOKORO_VOICES = {"female": "af_heart", "male": "am_michael"}

    def __init__(self):
        self._kokoro = None
        self._kokoro_lock = threading.Lock()
        self.orpheus_available = settings.tts_engine in ("auto", "orpheus")

    def _get_kokoro(self):

        if self._kokoro is None:
            from kokoro_onnx import Kokoro

            self._kokoro = Kokoro(settings.kokoro_model_path, settings.kokoro_voices_path)

        return self._kokoro

    def engine_name(self) -> str:
        return "orpheus" if self.orpheus_available else "kokoro"

    def synthesize(self, text: str, gender: str = "female") -> bytes:

        if self.orpheus_available:
            try:
                response = groq_client().audio.speech.create(
                    model=settings.orpheus_model,
                    voice=self.ORPHEUS_VOICES.get(gender, "hannah"),
                    input=text,
                    response_format="wav",
                )
                return response.read()

            except Exception as error:
                # Terms not accepted, rate limited, or unavailable:
                # switch to the local engine for the rest of the run.
                print(f"[tts] Orpheus unavailable ({str(error)[:120]}), using local Kokoro")
                self.orpheus_available = False

        with self._kokoro_lock:
            samples, sample_rate = self._get_kokoro().create(
                text,
                voice=self.KOKORO_VOICES.get(gender, "af_heart"),
                speed=1.05,
                lang="en-us",
            )

        return _to_wav(samples, sample_rate)
