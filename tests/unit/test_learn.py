import json

from coach.learn import Progress
from config.settings import settings


def test_readiness_combines_quiz_and_interview(tmp_path, monkeypatch):

    monkeypatch.setattr(settings, "coach_data_dir", str(tmp_path))
    (tmp_path / "sessions").mkdir()
    (tmp_path / "sessions" / "a.json").write_text(json.dumps(
        {"date": "2026-12-18 10:00", "topic_scores": {"MCP": 6.0, "General": 9}}), encoding="utf-8")

    progress = Progress()
    progress.add_quiz("MCP", 7, 7)
    progress.add_quiz("A2A", 10, 10)
    progress.add_rating("abc", 4, "good")
    progress.add_rating("abc", 5)            # re-rating replaces, not duplicates
    progress.set_confidence("MCP", 9)        # clamped to 5

    r = progress.readiness()
    topics = {t["topic"]: t for t in r["topics"]}

    assert topics["MCP"]["score"] == round(0.65 * 60 + 0.35 * 100)
    assert topics["A2A"]["score"] == 60                 # quiz alone caps at 60
    assert topics["RAG design"]["status"] == "Not started"
    assert topics["MCP"]["confidence"] == 5
    assert r["average_rating"] == 5
    assert r["next"][0]["topic"] not in ("MCP", "A2A")  # untouched topics come first
