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


EXPLAINER_PROMPT = """You are a great teacher making a short animated whiteboard explainer (like a 3Blue1Brown / Kurzgesagt style
video) for a senior AI engineer preparing for interviews. A narrator speaks while a diagram builds up step by step.

SUBJECT: {subject}

Use the reference notes (the learner's own course and video notes) as your source of truth:
{notes}

Return a JSON object:
{{
  "title": "short title",
  "nodes": [
    {{"id": "n1", "label": "max 3 words", "kind": "user|agent|llm|tool|db|server|doc|process|memory|layer",
      "col": 1, "row": 1}}
  ],
  "steps": [
    {{
      "say": "1-3 spoken sentences, conversational, plain language first then the precise term",
      "show": ["node ids that appear in this step"],
      "connect": [["from_id", "to_id", "short edge label or empty"]],
      "flow": [["from_id", "to_id"]],
      "focus": ["node ids to highlight now"],
      "note": "optional on-screen key term or formula, max 8 words"
    }}
  ],
  "recap": "one sentence summary the learner can repeat in an interview"
}}
Layout: a grid with col 1-5 (left to right) and row 1-4 (top to bottom). Give every node a unique (col,row).
Lay the main flow left to right. 5-9 nodes. Use kind "layer" for stacked layers (e.g. transformer layers, index levels).
Steps: 6-10 steps, each adding a little. "flow" animates data moving along an existing or new connection;
use it to show requests and responses travelling. Only connect nodes that are shown in that step or earlier.
Accuracy first: never invent protocol, API or product details that the notes or well-established knowledge don't support."""

KINDS = {"user", "agent", "llm", "tool", "db", "server", "doc", "process", "memory", "layer"}


def clean_scene(scene: dict) -> dict:
    """
    Make an LLM-written scene safe to draw: unique grid cells, known
    node kinds, and steps that only reference nodes that exist.
    """

    nodes, used = [], set()

    for n in scene.get("nodes", [])[:12]:
        if not n.get("id"):
            continue
        col = min(5, max(1, int(n.get("col", 1) or 1)))
        row = min(4, max(1, int(n.get("row", 1) or 1)))
        while (col, row) in used:                      # nudge overlapping nodes to a free cell
            row = row % 4 + 1
            if (col, row) in used and row == 1:
                col = col % 5 + 1
        used.add((col, row))
        kind = n.get("kind") if n.get("kind") in KINDS else "process"
        nodes.append({"id": str(n["id"]), "label": str(n.get("label", ""))[:28], "kind": kind, "col": col, "row": row})

    ids = {n["id"] for n in nodes}
    pair = lambda e: isinstance(e, (list, tuple)) and len(e) >= 2 and e[0] in ids and e[1] in ids

    steps = []

    for s in scene.get("steps", [])[:12]:
        if not s.get("say"):
            continue
        steps.append({
            "say": str(s["say"]),
            "show": [i for i in s.get("show", []) if i in ids],
            "connect": [[e[0], e[1], str(e[2]) if len(e) > 2 and e[2] else ""] for e in s.get("connect", []) if pair(e)],
            "flow": [[e[0], e[1]] for e in s.get("flow", []) if pair(e)],
            "focus": [i for i in s.get("focus", []) if i in ids],
            "note": str(s.get("note", ""))[:80],
        })

    layout(nodes, [e for s in steps for e in s["connect"]] or [e for s in steps for e in s["flow"]])

    return {"title": scene.get("title", ""), "nodes": nodes, "steps": steps, "recap": scene.get("recap", "")}


def layout(nodes: list[dict], edges: list[list]) -> None:
    """
    Layered left-to-right layout: a node's column is how many hops it is
    from a starting node, so arrows mostly point right and don't cut
    through other boxes. The model's own row order breaks ties.
    Columns and rows may be fractional: the page spreads them evenly.
    """

    ids = [n["id"] for n in nodes]
    out = {i: [] for i in ids}
    incoming = {i: 0 for i in ids}

    for a, b, *_ in edges:
        if b not in out[a] and a != b:
            out[a].append(b)
            incoming[b] += 1

    depth = {}
    starts = [i for i in ids if incoming[i] == 0] or ids[:1]
    queue = [(i, 0) for i in starts]

    while queue:                                       # breadth-first: first visit wins, so cycles terminate
        node_id, d = queue.pop(0)
        if node_id in depth:
            continue
        depth[node_id] = d
        queue.extend((nxt, d + 1) for nxt in out[node_id] if nxt not in depth)

    for n in nodes:                                    # unconnected nodes keep the model's column
        depth.setdefault(n["id"], max(0, n["col"] - 1))

    # A column holds at most 4 nodes; push overflow to the right
    by_col: dict[int, list[dict]] = {}
    for n in sorted(nodes, key=lambda n: (depth[n["id"]], n["row"])):
        col = depth[n["id"]]
        while len(by_col.get(col, [])) >= 4:
            col += 1
        by_col.setdefault(col, []).append(n)

    columns = sorted(by_col)

    def place(cols: list[int], xs: list[float], center: float, gap: float) -> None:
        for col, x in zip(cols, xs):
            members = by_col[col]
            for idx, n in enumerate(members):
                n["col"] = round(x, 2)
                n["row"] = round(min(4.2, max(0.8, center + (idx - (len(members) - 1) / 2) * gap)), 2)

    if len(columns) <= 5:
        spacing = min(1.6, 4 / max(1, len(columns) - 1)) if len(columns) > 1 else 0
        first = 3 - spacing * (len(columns) - 1) / 2
        place(columns, [first + k * spacing for k in range(len(columns))], 2.5, 1.05)
    else:
        # Long chains wrap into a U: left-to-right on top, right-to-left below (reads like a loop)
        half = (len(columns) + 1) // 2
        top, bottom = columns[:half], columns[half:]
        spacing = 4 / max(1, half - 1)
        place(top, [1 + k * spacing for k in range(len(top))], 1.5, 0.9)
        place(bottom, [5 - k * spacing for k in range(len(bottom))], 3.6, 0.9)


class ExplainerBuilder:
    """
    Animated, narrated diagram explainers for a topic or any question.
    Cached on disk: each subject costs one LLM call.
    """

    def __init__(self, knowledge: KnowledgeBase):

        self.knowledge = knowledge
        self.dir = Path(settings.coach_data_dir) / "explainers"
        self.dir.mkdir(parents=True, exist_ok=True)

    def explain(self, subject: str, refresh: bool = False) -> dict:

        subject = subject.strip()[:200]
        path = self.dir / f"{slug(subject)[:80]}.json"

        if path.exists() and not refresh:
            return json.loads(path.read_text(encoding="utf-8"))

        query = CONCEPT_TOPICS.get(subject, subject)
        results = self.knowledge.search(query, top_k=5, candidates=12)
        notes = KnowledgeBase.format_notes(results, max_chars=6000)

        scene = chat_json(
            [{"role": "user", "content": EXPLAINER_PROMPT.format(subject=query, notes=notes)}],
            model=settings.evaluator_model,
            temperature=0.4,
            max_tokens=4000,
        )

        scene = clean_scene(scene)

        if len(scene["steps"]) < 2 or len(scene["nodes"]) < 2:
            raise ValueError("The model returned an unusable diagram; try again.")

        scene["subject"] = subject
        scene["sources"] = sorted({r["document"]["source"] for r in results})

        path.write_text(json.dumps(scene, indent=2, ensure_ascii=False), encoding="utf-8")

        return scene
