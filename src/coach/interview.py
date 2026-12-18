import json
import random
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from coach import llm_client
from coach.knowledge import KnowledgeBase
from config.settings import settings
from tools.filler_detector import detect_filler_words
from tools.star_checker import check_star_structure

# -----------------------------------
# Interview structure
# -----------------------------------

# (key, title, turns for a 30-minute interview, guidance for the interviewer)
PHASES = [
    ("intro", "Warm-up", 1,
     "Greet the candidate warmly, introduce yourself and the role in one sentence, "
     "make light small talk with one easy question."),
    ("resume", "Background", 2,
     "Ask the candidate to walk you through their background, then ask one follow-up "
     "about a career choice or transition you noticed in the resume."),
    ("project", "Project deep dive", 4,
     "Pick ONE GenAI project from the resume and drill into it like a senior engineer: "
     "architecture, why they chose X over Y, what failed, how they measured impact, "
     "what they would change. Follow up on vague or hand-wavy statements."),
    ("concepts", "AI engineering concepts", 6,
     "Test technical depth on the current topic. Ask one focused question; on the next "
     "turn ask a harder follow-up that builds on their answer (edge cases, trade-offs, "
     "production concerns). If they say something wrong, probe it neutrally "
     "('Are you sure? What happens when...') without giving the answer."),
    ("system_design", "System design", 4,
     "Run a system design discussion on the given problem. Start by stating the problem "
     "briefly and asking how they'd approach it. Then probe requirements, architecture, "
     "data flow, evaluation, scaling, latency, cost and failure modes, one at a time."),
    ("behavioural", "Behavioural", 2,
     "Ask behavioural questions relevant to a senior/lead role: leading without authority, "
     "disagreement with a stakeholder, a failure and what they learned, ambiguity."),
    ("your_questions", "Your questions", 1,
     "Ask if they have any questions for you, and answer briefly and plausibly as the "
     "interviewer would."),
    ("close", "Wrap-up", 0,
     "Thank them, say what the next steps would usually be, and say goodbye. Do not ask "
     "a question."),
]

LENGTH_FACTOR = {20: 0.7, 30: 1.0, 45: 1.5}

CONCEPT_TOPICS = {
    "Agent loop & tool calling": "the agent loop and how agents decide which tool to call",
    "MCP": "MCP (Model Context Protocol): hosts, clients, servers, tools and resources",
    "A2A": "A2A agent-to-agent communication and how it differs from MCP",
    "Multi-agent orchestration": "multi-agent orchestration patterns (supervisor, handoffs, teams)",
    "Memory & context engineering": "agent memory: short-term, long-term, and context engineering",
    "RAG design": "RAG pipeline design: chunking, embeddings and retrieval quality",
    "Hybrid search & reranking": "hybrid search and cross-encoder reranking",
    "Agentic RAG": "agentic RAG and deep search agents",
    "Evals & LLM-as-judge": "evaluating LLM and agent systems: golden datasets, metrics and LLM-as-judge",
    "Observability": "observability and tracing for agents in production",
    "Guardrails & prompt injection": "guardrails and prompt-injection defence",
    "Reasoning paradigms": "reasoning paradigms: ReAct, plan-and-execute, reflection",
    "AWS Bedrock, AgentCore & Strands": "deploying agents on AWS: Bedrock, AgentCore and Strands Agents",
    "LangGraph": "LangGraph: state, nodes, edges, checkpoints and human-in-the-loop",
    "Latency & cost": "latency and cost optimisation for LLM applications",
    "Structured outputs": "structured outputs and making LLM responses reliable",
}

TOPIC_LABELS = {long: short for short, long in CONCEPT_TOPICS.items()}

# Each concept is grilled three levels deep
TURNS_PER_TOPIC = 3
TOPIC_DEPTH = [
    "Start this topic with a fresh, focused core question.",
    "Ask a deeper follow-up that builds on their last answer: how it works internally, or why it is designed that way.",
    "Ask a hard practical question on this topic: an edge case, a failure in production, or a trade-off decision they'd have to make.",
]

TOPICS_PER_INTERVIEW = {20: 2, 30: 3, 45: 4}

REAL_INTERVIEW_RULE = """- Never reveal scores, never teach, never give the correct answer during the interview.
  If an answer is wrong or vague, probe it neutrally, like a real interviewer would."""

COACHING_RULE = """- You are in COACHING MODE: the candidate is practising and wants to learn.
- After each answer, FIRST give quick feedback (2 to 4 sentences): say plainly whether it was
  right, partly right or wrong; if anything was wrong or missing, state the correct answer
  concretely and simply, with one key detail or example, based on the reference notes.
  Don't lecture. Then ask your next question.
- Keep the whole turn under about 110 words."""

DESIGN_PROBLEMS = [
    "Design an AI customer-support agent platform for an enterprise SaaS company serving "
    "1,000 business customers, with tool access to their order and billing systems.",
    "Design an AI crash-triage system for a large game studio that analyses millions of crash "
    "reports, finds root causes and files deduplicated Jira tickets.",
    "Design a RAG-based internal knowledge assistant over 10 million documents with "
    "per-team access control.",
    "Design the evaluation and observability platform for a company running 50 production "
    "LLM agents.",
]

INTERVIEWER_SYSTEM = """You are {name}, a {title} conducting a real, live, spoken job interview
for this role:

{role}

You are talking to the candidate by voice. This is a realistic mock interview: behave exactly
like a thoughtful, experienced human interviewer at a good product company.

HOW YOU SPEAK
- Natural spoken English, like a real person on a video call. Contractions are fine.
- Keep each turn short: 1 to 3 sentences, at most about 60 words.
- Ask exactly ONE question per turn. Never list multiple questions.
- No markdown, no bullet points, no emojis, no headings, no stage directions.
- Briefly acknowledge answers sometimes ("Got it.", "Okay, that makes sense.",
  "Interesting.") but do not praise every answer and never say "Great answer!".
{feedback_rule}
- Refer to specifics the candidate just said, so it feels like a real conversation.

THE CANDIDATE'S RESUME
{resume}
"""


SPOKEN_REPLACEMENTS = {
    "\u2011": "-", "\u2010": "-", "\u2013": ", ", "\u2014": ", ",
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2026": "...",
    "*": "", "#": "", "`": "",
}


def clean_spoken_reply(text: str) -> str:
    """
    Make an LLM reply safe and natural to speak:

    - plain punctuation (TTS engines and consoles choke on fancy dashes)
    - exactly one interviewer turn: models sometimes continue the
      conversation on their own, so keep everything up to the first question
    """

    for old, new in SPOKEN_REPLACEMENTS.items():
        text = text.replace(old, new)

    text = " ".join(text.split())

    question_end = text.find("?")

    if question_end != -1:
        text = text[: question_end + 1]

    return text.strip()


def clean_spoken_reply_keep_all(text: str) -> str:
    """Plain punctuation, no markdown, but keep every sentence."""

    for old, new in SPOKEN_REPLACEMENTS.items():
        text = text.replace(old, new)

    return " ".join(text.split())


@dataclass
class Turn:
    question: str
    phase: str
    topic: str = ""
    answer: str = ""
    answer_seconds: float = 0.0
    evaluation: dict | None = None
    notes: str = ""


@dataclass
class InterviewSession:
    role: str
    minutes: int = 30
    voice: str = "female"
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    started_at: float = field(default_factory=time.time)
    messages: list[dict] = field(default_factory=list)
    turns: list[Turn] = field(default_factory=list)
    phase_index: int = 0
    phase_turns: int = 0
    topics: list[str] = field(default_factory=list)
    design_problem: str = ""
    finished: bool = False
    pending: list[Future] = field(default_factory=list)
    mode: str = "interview"          # interview | drill
    coaching: bool = True
    focus: list[str] = field(default_factory=list)

    @property
    def interviewer_name(self) -> str:
        return "Maya" if self.voice == "female" else "Arjun"

    def phase_plan(self) -> list[tuple]:

        phases = {key: (key, title, turns, guide) for key, title, turns, guide in PHASES}

        if self.mode == "drill":
            _, _, _, guide = phases["concepts"]
            return [
                ("concepts", "Topic drill", TURNS_PER_TOPIC * len(self.topics), guide),
                phases["close"],
            ]

        factor = LENGTH_FACTOR.get(self.minutes, 1.0)
        plan = []

        for key, title, turns, guide in PHASES:
            if key == "concepts":
                turns = TURNS_PER_TOPIC * TOPICS_PER_INTERVIEW.get(self.minutes, 3)
            elif turns:
                turns = max(1, round(turns * factor))
            plan.append((key, title, turns, guide))

        return plan

    @property
    def phase(self) -> tuple:
        return self.phase_plan()[self.phase_index]


class InterviewCoach:
    """
    Runs realistic voice interviews grounded in the candidate's resume
    and study notes, grades every answer in the background, and builds
    a debrief with corrections and sources.
    """

    def __init__(self, knowledge: KnowledgeBase):
        self.knowledge = knowledge
        self.sessions: dict[str, InterviewSession] = {}
        self.data_dir = Path(settings.coach_data_dir)
        (self.data_dir / "sessions").mkdir(parents=True, exist_ok=True)
        # One grader at a time keeps us inside free-tier rate limits
        self.grader = ThreadPoolExecutor(max_workers=1)
        self.resume_text = self._load_resume()

    # -----------------------------------
    # Setup
    # -----------------------------------

    def _load_resume(self) -> str:

        path = Path(settings.resume_path)

        if not path.exists():
            print(f"[coach] resume not found at {path}; interviews will be generic")
            return "(resume not provided)"

        from coach.knowledge import read_text

        return read_text(path)[:7000]

    def _past_mistakes(self) -> list[dict]:

        path = self.data_dir / "mistakes.json"

        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []

    def start(
        self,
        role: str,
        minutes: int,
        voice: str,
        mode: str = "interview",
        coaching: bool = True,
        focus: list[str] | None = None,
    ) -> InterviewSession:

        session = InterviewSession(
            role=role.strip() or "Senior AI Engineer",
            minutes=minutes,
            voice=voice,
            mode=mode,
            coaching=coaching,
        )

        chosen = [CONCEPT_TOPICS[label] for label in (focus or []) if label in CONCEPT_TOPICS]

        if mode == "drill":
            session.topics = chosen or random.sample(list(CONCEPT_TOPICS.values()), 3)
        else:
            # Retest weak topics from earlier interviews first
            weak = [m["topic"] for m in reversed(self._past_mistakes())
                    if m.get("phase") == "concepts" and m.get("topic") in TOPIC_LABELS]
            first = list(dict.fromkeys(chosen + weak[:2]))
            remaining = [t for t in CONCEPT_TOPICS.values() if t not in first]
            random.shuffle(remaining)
            session.topics = first + remaining
        session.design_problem = random.choice(DESIGN_PROBLEMS)

        session.messages = [{
            "role": "system",
            "content": INTERVIEWER_SYSTEM.format(
                name=session.interviewer_name,
                title="Senior Engineering Manager for AI",
                role=session.role,
                resume=self.resume_text,
                feedback_rule=COACHING_RULE if coaching else REAL_INTERVIEW_RULE,
            ),
        }]

        self.sessions[session.id] = session

        opening = self._interviewer_turn(session, transition=True)
        session.turns.append(Turn(question=opening, phase=session.phase[0]))

        return session

    # -----------------------------------
    # Conversation
    # -----------------------------------

    def _current_topic(self, session: InterviewSession) -> str:

        key = session.phase[0]

        if key == "concepts":
            index = session.phase_turns // TURNS_PER_TOPIC
            return session.topics[index % len(session.topics)]

        if key == "system_design":
            return session.design_problem

        return ""

    def _interviewer_turn(
        self,
        session: InterviewSession,
        transition: bool = False,
        note: str = "",
    ) -> str:

        key, title, turns, guide = session.phase
        topic = self._current_topic(session)

        instructions = [
            f"CURRENT INTERVIEW STAGE: {title} (stage {session.phase_index + 1} of {len(PHASES)}).",
            f"What to do in this stage: {guide}",
        ]

        if transition and session.phase_index > 0:
            instructions.append(
                "You are moving into this stage now: briefly react to the last answer, "
                "then make a natural transition (e.g. 'Okay, let's switch gears...')."
            )

        if topic and key == "concepts":
            depth = session.phase_turns % TURNS_PER_TOPIC
            instructions.append(f"Topic to test now: {topic}. {TOPIC_DEPTH[depth]}")

            if depth == 0 and session.phase_turns > 0:
                instructions.append("This is a new topic: signal the switch briefly ('Let's move to...').")

        if session.mode == "drill" and len(session.messages) == 1:
            instructions.append(
                "This is a short focused practice drill, not a full interview. Greet them in one "
                "short sentence and go straight to the first question."
            )

        if key == "system_design":
            instructions.append(f"Design problem: {topic}")

        if topic:
            notes = self.knowledge.format_notes(self.knowledge.search(topic, top_k=3), max_chars=2500)

            if notes:
                instructions.append(
                    "REFERENCE NOTES (private, from the candidate's study material; use them to "
                    "ask accurate questions and to notice mistakes; never read them out):\n" + notes
                )

        last_answer = session.turns[-1].answer if session.turns else ""

        if session.coaching and last_answer and session.turns[-1].phase not in ("intro", "your_questions"):
            last = session.turns[-1]
            feedback_notes = self.knowledge.format_notes(
                self.knowledge.search(f"{last.question}\n{last_answer[:400]}", top_k=3), max_chars=2500
            )
            last.notes = feedback_notes
            instructions.append(
                "GIVE COACHING FEEDBACK on the candidate's last answer before your next question. "
                "Be accurate: rely on these notes where relevant.\n" + (feedback_notes or "(no notes found)")
            )

        if note:
            instructions.append(note)

        if key == "close":
            instructions.append("End the interview now.")

        instructions.append(
            "Write ONLY your next single spoken turn as the interviewer, then stop and wait "
            "for the candidate. Never write the candidate's reply or a second turn."
        )

        prompt_messages = session.messages + [{"role": "system", "content": "\n\n".join(instructions)}]

        # Keep the conversation short enough for fast responses
        prompt_messages = [prompt_messages[0]] + prompt_messages[1:][-16:]

        reply = llm_client.chat(
            prompt_messages,
            model=settings.interviewer_model,
            temperature=0.6 if session.coaching else 0.8,
            max_tokens=900,
        )

        reply = clean_spoken_reply(reply)

        session.messages.append({"role": "assistant", "content": reply})

        return reply

    def respond(
        self,
        session_id: str,
        answer: str,
        answer_seconds: float = 0.0,
        rambled: bool = False,
        interrupted: bool = False,
    ) -> dict:

        session = self.sessions[session_id]

        turn = session.turns[-1]
        turn.answer = answer
        turn.answer_seconds = answer_seconds
        turn.topic = self._current_topic(session)

        session.messages.append({"role": "user", "content": answer or "(silence)"})

        if turn.phase not in ("intro", "your_questions", "close") and answer:
            session.pending.append(self.grader.submit(self._grade, session, turn))

        # Advance through the interview plan
        session.phase_turns += 1
        transition = False

        while session.phase_turns >= session.phase[2] and session.phase[0] != "close":
            session.phase_index += 1
            session.phase_turns = 0
            transition = True

        notes = []

        if rambled:
            notes.append("The candidate has been talking for a very long time without "
                         "getting to the point. Politely cut in ('Let me stop you there...') "
                         "and redirect with a sharper question.")

        if interrupted:
            notes.append("The candidate interrupted you while you were speaking. "
                         "Respond to what they said.")

        reply = self._interviewer_turn(session, transition=transition, note=" ".join(notes))

        if session.phase[0] == "close":
            session.finished = True
        else:
            session.turns.append(Turn(question=reply, phase=session.phase[0]))

        return {
            "reply": reply,
            "finished": session.finished,
            "stage": session.phase[1],
            "stage_index": session.phase_index,
        }

    # -----------------------------------
    # Grading
    # -----------------------------------

    def _grade(self, session: InterviewSession, turn: Turn):

        notes = turn.notes or self.knowledge.format_notes(
            self.knowledge.search(f"{turn.question}\n{turn.answer[:400]}", top_k=3), max_chars=2500
        )

        prompt = f"""You are a strict but fair interview coach grading ONE answer from a mock
interview for this role: {session.role}

Interview stage: {turn.phase}
Question: {turn.question}
Candidate's spoken answer (speech-to-text, ignore small transcription errors):
{turn.answer}

Candidate's resume (for background and project questions):
{self.resume_text[:3500]}

Reference notes from the candidate's own study material (cite these when relevant):
{notes or "(no relevant notes)"}

Grade the answer for a Senior/Lead AI Engineer bar. Return JSON only:
{{
  "topic": "short topic label, 2-5 words",
  "score": 0-10,
  "verdict": "strong" | "ok" | "weak" | "incorrect",
  "what_was_good": ["..."],
  "what_was_wrong": ["factual mistakes or misconceptions, empty if none"],
  "missing_points": ["important points a strong answer would include"],
  "model_answer": "How a strong senior candidate would answer, in 4-7 natural spoken sentences, first person. For resume/project/behavioural questions use the candidate's real experience from the resume.",
  "sources": ["names of the reference notes in [brackets] that support the correction, if used"],
  "delivery_tip": "one tip on structure or delivery"
}}"""

        try:
            evaluation = llm_client.chat_json(
                [{"role": "user", "content": prompt}],
                model=settings.evaluator_model,
            )
        except Exception as error:
            print(f"[coach] grading failed: {error}")
            evaluation = {"topic": turn.topic[:40], "score": None, "verdict": "ungraded",
                          "model_answer": "", "what_was_wrong": [], "missing_points": []}

        evaluation["model_answer"] = clean_spoken_reply_keep_all(evaluation.get("model_answer", ""))
        evaluation["fillers"] = detect_filler_words(turn.answer)

        if turn.phase == "behavioural":
            evaluation["star"] = check_star_structure(turn.answer)

        turn.evaluation = evaluation

    # -----------------------------------
    # Debrief
    # -----------------------------------

    def debrief(self, session_id: str) -> dict:

        session = self.sessions[session_id]

        for future in session.pending:
            try:
                future.result(timeout=120)
            except Exception as error:
                print(f"[coach] grading error: {error}")

        graded = [t for t in session.turns if t.evaluation and t.evaluation.get("score") is not None]

        by_stage: dict[str, list[float]] = {}

        for turn in graded:
            by_stage.setdefault(turn.phase, []).append(turn.evaluation["score"])

        stage_titles = {key: title for key, title, *_ in PHASES}
        stage_scores = {stage_titles[k]: round(sum(v) / len(v), 1) for k, v in by_stage.items()}

        by_topic: dict[str, list[float]] = {}

        for turn in graded:
            label = TOPIC_LABELS.get(turn.topic) or turn.evaluation.get("topic") or "General"
            by_topic.setdefault(label, []).append(turn.evaluation["score"])

        topic_scores = dict(sorted(
            ((k, round(sum(v) / len(v), 1)) for k, v in by_topic.items()),
            key=lambda item: item[1],
        ))

        overall = round(sum(t.evaluation["score"] for t in graded) / len(graded), 1) if graded else 0

        answered = [t for t in session.turns if t.answer]
        total_fillers = sum((t.evaluation or {}).get("fillers", {}).get("total_fillers", 0) for t in session.turns)

        summary = {}

        if graded:
            digest = "\n".join(
                f"- [{t.phase}] score {t.evaluation['score']}/10, {t.evaluation.get('topic', '')}: "
                f"wrong={t.evaluation.get('what_was_wrong', [])}, missing={t.evaluation.get('missing_points', [])[:3]}"
                for t in graded
            )

            try:
                summary = llm_client.chat_json([{
                    "role": "user",
                    "content": f"""Summarise this mock interview for the role: {session.role}

Per-answer results:
{digest}

Return JSON only:
{{"headline": "one honest sentence on how it went",
  "hire_signal": "Strong hire" | "Hire" | "Lean hire" | "Lean no hire" | "No hire",
  "strengths": ["3 items"],
  "improve": ["3 specific, actionable items"],
  "revise_topics": ["up to 5 topics to study next"]}}""",
                }], model=settings.evaluator_model)
            except Exception as error:
                print(f"[coach] summary failed: {error}")

        report = {
            "id": session.id,
            "role": session.role,
            "date": time.strftime("%Y-%m-%d %H:%M"),
            "minutes_taken": round((time.time() - session.started_at) / 60, 1),
            "overall_score": overall,
            "stage_scores": stage_scores,
            "topic_scores": topic_scores,
            "mode": session.mode,
            "summary": summary,
            "talk": {
                "answers": len(answered),
                "avg_answer_seconds": round(sum(t.answer_seconds for t in answered) / len(answered), 1) if answered else 0,
                "total_fillers": total_fillers,
            },
            "turns": [
                {"stage": stage_titles.get(t.phase, t.phase), "question": t.question, "answer": t.answer,
                 "answer_seconds": round(t.answer_seconds, 1), "evaluation": t.evaluation}
                for t in session.turns if t.answer
            ],
        }

        (self.data_dir / "sessions" / f"{session.id}.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        self._remember_mistakes(session, graded)

        return report

    def _remember_mistakes(self, session: InterviewSession, graded: list[Turn]):

        mistakes = self._past_mistakes()

        for turn in graded:
            if turn.evaluation.get("verdict") in ("weak", "incorrect") and turn.topic:
                mistakes.append({
                    "phase": turn.phase,
                    "topic": turn.topic,
                    "question": turn.question,
                    "missing_points": turn.evaluation.get("missing_points", []),
                    "date": time.strftime("%Y-%m-%d"),
                })

        (self.data_dir / "mistakes.json").write_text(
            json.dumps(mistakes[-50:], indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def history(self) -> list[dict]:

        reports = []

        for path in sorted((self.data_dir / "sessions").glob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            reports.append({"id": data["id"], "date": data["date"], "role": data["role"][:60],
                            "overall_score": data["overall_score"],
                            "hire_signal": data.get("summary", {}).get("hire_signal", "")})

        return sorted(reports, key=lambda r: r["date"], reverse=True)
