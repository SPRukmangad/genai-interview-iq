"""
Learn mode and progress tracking.

- LessonBuilder turns your own notes on a topic into a short animated
  lesson: plain-language concept cards, then a quiz. Lessons are cached
  on disk, so each topic costs one LLM call ever (until you refresh it).

- Progress stores quiz results, session ratings and self-confidence, and
  combines them with interview scores into an "interview readiness"
  score per topic and overall.
"""

import json
import re
from datetime import datetime
from pathlib import Path

from coach.interview import CONCEPT_TOPICS
from coach.knowledge import KnowledgeBase
from coach.llm_client import chat_json
from config.settings import settings


LESSON_PROMPT = """You are a brilliant teacher preparing a senior AI engineer for job interviews.
Teach the topic below using ONLY the reference notes (they come from the learner's own bootcamp, course and video notes).
Explain like to a smart friend: plain language first, then the precise technical terms.

TOPIC: {topic}
WHAT IT COVERS: {description}

REFERENCE NOTES:
{notes}

Return a JSON object:
{{
  "tagline": "one catchy sentence about why this topic matters in interviews",
  "cards": [
    {{
      "emoji": "one emoji",
      "title": "short concept name",
      "simple": "2-3 sentence plain-language explanation, no jargon",
      "analogy": "one everyday analogy",
      "points": ["3-5 precise technical key points an interviewer expects"],
      "say_it": "one crisp sentence the learner could say in an interview"
    }}
  ],
  "flow": ["4-7 short steps showing how the pieces work together, in order"],
  "pitfalls": [{{"wrong": "a common wrong belief or answer", "right": "the correction"}}],
  "quiz": [
    {{
      "q": "question",
      "options": ["A", "B", "C", "D"],
      "answer": 0,
      "why": "why the right answer is right and the tempting wrong one is wrong"
    }}
  ]
}}
Accuracy matters more than coverage: state only facts the notes support or that are standard,
well-established knowledge. Never invent protocol, API or product details; if unsure, leave it out.
Rules: 3-4 pitfalls. 5-6 cards building from basics to production concerns. 7 quiz questions: mix definitions,
"which would you use when", scenario/debugging and one "spot the misconception". Options must be
plausible; vary the position of the correct answer. Keep every string concise."""


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


class LessonBuilder:

    def __init__(self, knowledge: KnowledgeBase):

        self.knowledge = knowledge
        self.dir = Path(settings.coach_data_dir) / "lessons"
        self.dir.mkdir(parents=True, exist_ok=True)

    def lesson(self, topic: str, refresh: bool = False) -> dict:

        if topic not in CONCEPT_TOPICS:
            raise KeyError(topic)

        path = self.dir / f"{slug(topic)}.json"

        if path.exists() and not refresh:
            return json.loads(path.read_text(encoding="utf-8"))

        description = CONCEPT_TOPICS[topic]
        results = self.knowledge.search(description, top_k=6, candidates=14)
        notes = KnowledgeBase.format_notes(results, max_chars=7000)

        lesson = chat_json(
            [{"role": "user", "content": LESSON_PROMPT.format(topic=topic, description=description, notes=notes)}],
            model=settings.evaluator_model,
            temperature=0.4,
            max_tokens=5000,
        )

        lesson["topic"] = topic
        lesson["sources"] = sorted({r["document"]["source"] for r in results})
        lesson["quiz"] = [q for q in lesson.get("quiz", [])
                          if isinstance(q.get("answer"), int) and 0 <= q["answer"] < len(q.get("options", []))]

        path.write_text(json.dumps(lesson, indent=2, ensure_ascii=False), encoding="utf-8")

        return lesson


class Progress:
    """
    Everything you did, in one small JSON file, plus a readiness score.
    """

    def __init__(self):

        self.data_dir = Path(settings.coach_data_dir)
        self.path = self.data_dir / "progress.json"

    # -------------------------------- storage

    def _load(self) -> dict:

        if self.path.exists():
            return json.loads(self.path.read_text(encoding="utf-8"))

        return {"quizzes": [], "ratings": [], "confidence": {}}

    def _save(self, data: dict) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @staticmethod
    def _now() -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M")

    def add_quiz(self, topic: str, correct: int, total: int) -> None:
        data = self._load()
        data["quizzes"].append({"date": self._now(), "topic": topic, "correct": correct, "total": total})
        self._save(data)

    def add_rating(self, session_id: str, stars: int, comment: str = "") -> None:
        data = self._load()
        data["ratings"] = [r for r in data["ratings"] if r["session_id"] != session_id]
        data["ratings"].append({"date": self._now(), "session_id": session_id,
                                "stars": max(1, min(5, stars)), "comment": comment[:500]})
        self._save(data)

    def set_confidence(self, topic: str, level: int) -> None:
        data = self._load()
        data["confidence"][topic] = max(1, min(5, level))
        self._save(data)

    # -------------------------------- readiness

    def _interview_scores(self) -> dict[str, list[tuple[str, float]]]:

        scores: dict[str, list[tuple[str, float]]] = {}

        for path in (self.data_dir / "sessions").glob("*.json"):
            session = json.loads(path.read_text(encoding="utf-8"))
            for topic, score in (session.get("topic_scores") or {}).items():
                if topic in CONCEPT_TOPICS:
                    scores.setdefault(topic, []).append((session["date"], float(score)))

        return scores

    @staticmethod
    def _label(score: float, started: bool) -> str:
        if not started:
            return "Not started"
        if score >= 80:
            return "Interview-ready"
        if score >= 60:
            return "Almost there"
        if score >= 35:
            return "Learning"
        return "Weak"

    def readiness(self) -> dict:
        """
        Per topic, 0-100:
          interview = recent interview scores (latest weighs most) x 10
          quiz      = best of the last 3 quizzes, in %
          both      -> 65% interview + 35% quiz
          quiz only -> capped at 60: knowing it on paper is not the same as saying it
        Overall = average over ALL topics, so untouched topics pull it down.
        """

        data = self._load()
        interviews = self._interview_scores()
        topics = []

        for topic in CONCEPT_TOPICS:

            history = sorted(interviews.get(topic, []))[-3:]
            interview = None

            if history:
                weights = range(1, len(history) + 1)
                interview = sum(w * s for w, (_, s) in zip(weights, history)) / sum(weights) * 10

            quizzes = [q for q in data["quizzes"] if q["topic"] == topic][-3:]
            quiz = max((100 * q["correct"] / q["total"] for q in quizzes if q["total"]), default=None)

            if interview is not None and quiz is not None:
                score = 0.65 * interview + 0.35 * quiz
            elif interview is not None:
                score = interview
            elif quiz is not None:
                score = min(60.0, quiz * 0.6)
            else:
                score = 0.0

            started = interview is not None or quiz is not None

            topics.append({
                "topic": topic,
                "score": round(score),
                "status": self._label(score, started),
                "interview": None if interview is None else round(interview),
                "quiz": None if quiz is None else round(quiz),
                "interviews_done": len(interviews.get(topic, [])),
                "quizzes_done": len([q for q in data["quizzes"] if q["topic"] == topic]),
                "confidence": data["confidence"].get(topic),
            })

        overall = round(sum(t["score"] for t in topics) / len(topics))

        not_ready = sorted((t for t in topics if t["score"] < 80), key=lambda t: t["score"])
        next_steps = []

        for t in not_ready[:3]:
            if t["quiz"] is None or t["quiz"] < 70:
                next_steps.append({"topic": t["topic"], "action": "learn",
                                   "why": "Learn the concepts and take the quiz"})
            else:
                next_steps.append({"topic": t["topic"], "action": "drill",
                                   "why": "You know it on paper; now say it out loud in a voice drill"})

        ratings = data["ratings"]

        return {
            "overall": overall,
            "status": self._label(overall, any(t["status"] != "Not started" for t in topics)),
            "ready_topics": sum(t["score"] >= 80 for t in topics),
            "total_topics": len(topics),
            "topics": topics,
            "next": next_steps,
            "quizzes_taken": len(data["quizzes"]),
            "average_rating": round(sum(r["stars"] for r in ratings) / len(ratings), 1) if ratings else None,
        }
