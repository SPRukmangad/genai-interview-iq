class ContextBuilder:
    """
    Builds formatted context from retrieved and
    reranked document chunks.
    """

    def __init__(
        self,
        max_context_characters: int = 4000,
    ):
        self.max_context_characters = max_context_characters

    def build_context(
        self,
        results: list[dict],
    ) -> str:

        context_parts = []

        current_length = 0

        for index, result in enumerate(
            results,
            start=1,
        ):
            document = result["document"]

            source = document["source"]

            content = document["content"]

            context_piece = f"[Source {index}: {source}]\n{content}"

            # Stop if adding this chunk exceeds
            # the context limit
            if current_length + len(context_piece) > self.max_context_characters:
                break

            context_parts.append(context_piece)

            current_length += len(context_piece)

        return "\n\n".join(context_parts)
