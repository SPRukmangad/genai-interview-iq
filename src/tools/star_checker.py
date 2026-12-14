def check_star_structure(answer: str) -> dict:
    """
    Check whether an interview answer contains the
    Situation, Task, Action, and Result components
    of the STAR framework.
    """

    answer_lower = answer.lower()

    star_keywords = {
        "situation": [
            "situation",
            "when",
            "at that time",
            "project",
            "challenge",
            "problem",
            "issue",
            "context",
        ],
        "task": [
            "my task",
            "my responsibility",
            "i was responsible",
            "i needed to",
            "my goal",
            "objective",
        ],
        "action": [
            "i did",
            "i implemented",
            "i created",
            "i built",
            "i worked",
            "i decided",
            "i used",
            "i solved",
        ],
        "result": [
            "result",
            "improved",
            "increased",
            "reduced",
            "achieved",
            "success",
            "impact",
            "outcome",
        ],
    }

    components = {}

    for component, keywords in star_keywords.items():
        components[component] = any(keyword in answer_lower for keyword in keywords)

    missing = [component for component, present in components.items() if not present]

    return {
        "situation": components["situation"],
        "task": components["task"],
        "action": components["action"],
        "result": components["result"],
        "missing": missing,
        "star_complete": len(missing) == 0,
    }
