class ConceptTracker:
    """
    Tracks concepts tested during an interview session.
    """

    def __init__(self):
        self.tested_concepts = []

    def add_concepts(
        self,
        concepts: list[str],
    ):
        for concept in concepts:
            normalized = concept.lower().strip()

            if normalized not in self.tested_concepts:
                self.tested_concepts.append(normalized)

    def get_tested_concepts(self) -> list[str]:
        return self.tested_concepts

    def clear(self):
        self.tested_concepts = []
