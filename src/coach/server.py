"""
Voice interview coach server.

Run:  uv run python src/coach/server.py
Open: http://127.0.0.1:8765
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from coach.interview import CONCEPT_TOPICS, InterviewCoach
from coach.knowledge import KnowledgeBase
from coach.learn import ExplainerBuilder, LessonBuilder, Progress
from coach.speech import Speaker, split_sentences, transcribe

WEB_DIR = Path(__file__).parent / "web"

print("[coach] loading knowledge base...")
knowledge = KnowledgeBase().load_or_build()
coach = InterviewCoach(knowledge)
speaker = Speaker()
lessons = LessonBuilder(knowledge)
explainers = ExplainerBuilder(knowledge)
progress = Progress()

app = FastAPI(title="GenAI Interview IQ - Voice Coach")


class StartRequest(BaseModel):
    role: str
    minutes: int = 30
    voice: str = "female"
    mode: str = "interview"
    coaching: bool = True
    focus: list[str] = []


class SpeakRequest(BaseModel):
    text: str
    voice: str = "female"


class QuizResult(BaseModel):
    topic: str
    correct: int
    total: int


class Rating(BaseModel):
    session_id: str
    stars: int
    comment: str = ""


class Confidence(BaseModel):
    topic: str
    level: int


def get_session(session_id: str):

    if session_id not in coach.sessions:
        raise HTTPException(404, "Interview session not found. Start a new one.")

    return coach.sessions[session_id]


@app.get("/")
def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/status")
def status():
    return {
        "notes_chunks": len(knowledge.store.documents),
        "notes_files": len(knowledge.sources),
        "resume_loaded": not coach.resume_text.startswith("(resume not provided)"),
        "voice_engine": speaker.engine_name(),
        "topics": list(CONCEPT_TOPICS),
    }


@app.post("/api/start")
def start(request: StartRequest):

    session = coach.start(
        request.role, request.minutes, request.voice,
        mode=request.mode, coaching=request.coaching, focus=request.focus,
    )

    return {
        "session_id": session.id,
        "interviewer": session.interviewer_name,
        "reply": session.messages[-1]["content"],
        "sentences": split_sentences(session.messages[-1]["content"]),
        "stages": [title for _, title, turns, _ in session.phase_plan()],
        "coaching": session.coaching,
    }


@app.post("/api/turn")
def turn(
    session_id: str = Form(...),
    audio: UploadFile = File(...),
    seconds: float = Form(0.0),
    rambled: bool = Form(False),
    interrupted: bool = Form(False),
):

    get_session(session_id)

    answer = transcribe(audio.file.read(), audio.filename or "answer.webm")

    if not answer:
        return {"heard": "", "reply": "", "sentences": [], "retry": True}

    result = coach.respond(session_id, answer, seconds, rambled, interrupted)

    return {"heard": answer, "sentences": split_sentences(result["reply"]), **result}


@app.post("/api/transcribe")
def transcribe_only(audio: UploadFile = File(...)):
    return {"text": transcribe(audio.file.read(), audio.filename or "test.webm")}


@app.post("/api/tts")
def tts(request: SpeakRequest):
    return Response(speaker.synthesize(request.text, request.voice), media_type="audio/wav")


@app.post("/api/end/{session_id}")
def end(session_id: str):

    get_session(session_id)

    return coach.debrief(session_id)


@app.get("/api/learn/{topic}")
def learn(topic: str, refresh: bool = False):

    try:
        return lessons.lesson(topic, refresh=refresh)
    except KeyError:
        raise HTTPException(404, f"Unknown topic: {topic}")


class ExplainRequest(BaseModel):
    subject: str
    refresh: bool = False


@app.post("/api/explain")
def explain(request: ExplainRequest):

    if len(request.subject.strip()) < 3:
        raise HTTPException(400, "Ask about a concept, e.g. 'How does HNSW work?'")

    try:
        return explainers.explain(request.subject, refresh=request.refresh)
    except ValueError as error:
        raise HTTPException(502, str(error))


@app.post("/api/quiz")
def quiz(result: QuizResult):
    progress.add_quiz(result.topic, result.correct, result.total)
    return progress.readiness()


@app.post("/api/rate")
def rate(rating: Rating):
    progress.add_rating(rating.session_id, rating.stars, rating.comment)
    return {"ok": True}


@app.post("/api/confidence")
def confidence(item: Confidence):
    progress.set_confidence(item.topic, item.level)
    return {"ok": True}


@app.get("/api/readiness")
def readiness():
    return progress.readiness()


@app.get("/api/history")
def history():
    return coach.history()


app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


if __name__ == "__main__":
    # Bound to this machine only: the server holds your API key and resume
    uvicorn.run(app, host="127.0.0.1", port=8765)
