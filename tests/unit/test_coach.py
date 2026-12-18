import json

from coach import interview as interview_module
from coach.interview import InterviewCoach
from coach.speech import split_sentences
from config.settings import settings


class FakeKnowledge:
    def search(self, query, top_k=4, candidates=12):
        return [{"document": {"source": "Week3 / mcp_explained", "content": "MCP connects agents to tools."}}]

    @staticmethod
    def format_notes(results, max_chars=3500):
        return "[Week3 / mcp_explained]\nMCP connects agents to tools."


def make_coach(tmp_path, monkeypatch, replies=None):
    monkeypatch.setattr(settings, "coach_data_dir", str(tmp_path))
    monkeypatch.setattr(settings, "resume_path", str(tmp_path / "missing.pdf"))

    calls = []

    def fake_chat(messages, model, temperature=0.7, json_mode=False, max_tokens=1200):
        calls.append(messages)
        return "Okay. Tell me more about that?"

    def fake_chat_json(messages, model, temperature=0.2):
        return {"topic": "MCP", "score": 4, "verdict": "weak", "what_was_good": [],
                "what_was_wrong": ["A2A is not the same as MCP"], "missing_points": ["agent-to-agent"],
                "model_answer": "MCP connects an agent to tools...", "sources": ["Week3 / mcp_explained"]}

    monkeypatch.setattr(interview_module.llm_client, "chat", fake_chat)
    monkeypatch.setattr(interview_module.llm_client, "chat_json", fake_chat_json)

    return InterviewCoach(FakeKnowledge()), calls


def test_split_sentences_merges_short_ones():
    pieces = split_sentences("Got it. That makes sense. Now, how would you evaluate the retriever in production?")

    assert pieces[0] == "Got it. That makes sense."
    assert pieces[1].startswith("Now, how")


def test_interview_progresses_through_stages_and_finishes(tmp_path, monkeypatch):
    coach, _ = make_coach(tmp_path, monkeypatch)

    session = coach.start("Staff AI Engineer", minutes=20, voice="female")
    total_turns = sum(turns for _, _, turns, _ in session.phase_plan())

    stages_seen = set()

    for _ in range(total_turns):
        result = coach.respond(session.id, "An answer about agents and tools.", 15)
        stages_seen.add(result["stage"])

    assert result["finished"] is True
    assert {"Project deep dive", "AI engineering concepts", "System design"} <= stages_seen


def test_interviewer_gets_private_notes_in_concept_stage(tmp_path, monkeypatch):
    coach, calls = make_coach(tmp_path, monkeypatch)

    session = coach.start("Staff AI Engineer", minutes=30, voice="male")

    while session.phase[0] != "concepts":
        coach.respond(session.id, "Answer.", 10)

    last_instructions = calls[-1][-1]["content"]

    assert "REFERENCE NOTES" in last_instructions
    assert session.interviewer_name == "Arjun"


def test_debrief_grades_answers_and_remembers_weak_topics(tmp_path, monkeypatch):
    coach, _ = make_coach(tmp_path, monkeypatch)

    session = coach.start("Staff AI Engineer", minutes=20, voice="female")

    for _ in range(8):
        coach.respond(session.id, "Basically MCP and A2A are the same.", 20)

    report = coach.debrief(session.id)

    assert report["overall_score"] == 4
    assert report["turns"][1]["evaluation"]["sources"] == ["Week3 / mcp_explained"]
    assert report["talk"]["total_fillers"] >= 1

    mistakes = json.loads((tmp_path / "mistakes.json").read_text(encoding="utf-8"))
    assert len(mistakes) >= 1
