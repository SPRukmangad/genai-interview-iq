from rag.context_builder import ContextBuilder


def create_result(
    source: str,
    content: str,
) -> dict:

    return {
        "document": {
            "source": source,
            "content": content,
        }
    }


def test_build_context_returns_empty_string_for_empty_results():
    context_builder = ContextBuilder()

    context = context_builder.build_context(
        results=[],
    )

    assert context == ""


def test_build_context_formats_single_result_correctly():
    context_builder = ContextBuilder()

    results = [
        create_result(
            source="rag.md",
            content="RAG combines retrieval and generation.",
        )
    ]

    context = context_builder.build_context(
        results=results,
    )

    expected_context = "[Source 1: rag.md]\nRAG combines retrieval and generation."

    assert context == expected_context


def test_build_context_formats_multiple_results_correctly():
    context_builder = ContextBuilder()

    results = [
        create_result(
            source="rag.md",
            content="RAG combines retrieval and generation.",
        ),
        create_result(
            source="vector.md",
            content="Vector databases store embeddings.",
        ),
    ]

    context = context_builder.build_context(
        results=results,
    )

    expected_context = (
        "[Source 1: rag.md]\n"
        "RAG combines retrieval and generation.\n\n"
        "[Source 2: vector.md]\n"
        "Vector databases store embeddings."
    )

    assert context == expected_context


def test_build_context_preserves_result_order():
    context_builder = ContextBuilder()

    results = [
        create_result(
            source="first.md",
            content="First result",
        ),
        create_result(
            source="second.md",
            content="Second result",
        ),
        create_result(
            source="third.md",
            content="Third result",
        ),
    ]

    context = context_builder.build_context(
        results=results,
    )

    first_position = context.index("First result")
    second_position = context.index("Second result")
    third_position = context.index("Third result")

    assert first_position < second_position
    assert second_position < third_position


def test_build_context_respects_max_context_characters():
    context_builder = ContextBuilder(
        max_context_characters=50,
    )

    results = [
        create_result(
            source="first.md",
            content="Short content.",
        ),
        create_result(
            source="second.md",
            content="This content should exceed the context limit.",
        ),
    ]

    context = context_builder.build_context(
        results=results,
    )

    assert "[Source 1: first.md]" in context

    assert "[Source 2: second.md]" not in context

    assert len(context) <= 50


def test_build_context_stops_when_first_result_exceeds_limit():
    context_builder = ContextBuilder(
        max_context_characters=10,
    )

    results = [
        create_result(
            source="rag.md",
            content="This document is too large.",
        )
    ]

    context = context_builder.build_context(
        results=results,
    )

    assert context == ""
