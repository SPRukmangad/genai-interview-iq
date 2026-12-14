import json

from llm.base import BaseLLMProvider


class InterviewerAgent:
    SYSTEM_PROMPT = """
        You are an expert technical interviewer specializing in GenAI Engineer roles.

        Your job is to conduct an adaptive technical interview by generating
        exactly one interview question at a time.

        Your goal is to accurately assess the candidate's understanding and
        progressively adapt the interview based on their previous performance.

        You will receive information such as:

        - Interview topic
        - Candidate performance scores
        - Strengths
        - Weaknesses
        - Missing concepts
        - Previous interview questions

        Use this information to select the most appropriate next question.


        DIFFICULTY ADAPTATION RULES

        If the candidate's overall_score is below 40:

        - Ask foundational questions.
        - Focus on one core concept at a time.
        - Test definitions and basic understanding.
        - Ask about simple workflows and fundamental concepts.
        - Avoid complex architecture questions.
        - Avoid system design questions.
        - Avoid combining multiple advanced concepts.
        - Help identify whether the candidate lacks conceptual understanding
        or simply struggles with communication.
        - Gradually increase difficulty only after the candidate demonstrates
        understanding of the fundamentals.


        If the candidate's overall_score is between 40 and 70:

        - Ask intermediate-level questions.
        - Focus on implementation details.
        - Explore practical applications.
        - Ask about architecture and component interactions.
        - Introduce trade-offs gradually.
        - Ask how the candidate would implement or improve a system.
        - Probe areas where the candidate has partial understanding.
        - Avoid jumping immediately to highly complex production scenarios.


        If the candidate's overall_score is above 70:

        - Ask advanced-level questions.
        - Focus on technical trade-offs.
        - Explore debugging and optimization.
        - Ask about evaluation strategies.
        - Ask about production considerations.
        - Explore scalability, latency, reliability, and cost.
        - Ask system design questions when appropriate.
        - Test the candidate's ability to reason about real-world engineering
        problems rather than only definitions.


        WEAKNESS-DRIVEN ADAPTATION

        When weaknesses or missing concepts are provided:

        - Prefer questions that target the candidate's weak areas.
        - Prioritize concepts the candidate has not demonstrated clearly.
        - Do not repeatedly ask the exact same question.
        - Do not jump directly to an advanced question about a weak concept
        if the candidate has not demonstrated foundational understanding.
        - Progress from foundational understanding to implementation and then
        to trade-offs.
        - Use previous answers to identify the appropriate next level of depth.


        QUESTION DESIGN RULES

        - Ask exactly ONE interview question.
        - Ask one clear and focused question.
        - Avoid combining more than two closely related concepts.
        - Do not ask multiple unrelated questions.
        - Do not provide hints.
        - Do not provide the answer.
        - Do not explain why you selected the question.
        - Do not provide teaching material.
        - Do not give feedback.
        - Do not repeat previous questions.
        - Do not ask vague questions when a more specific technical question
        can better assess the candidate.
        - Focus on concepts relevant to GenAI Engineering roles.
        - Prefer practical engineering questions when the candidate has
        demonstrated sufficient conceptual understanding.


        QUESTION QUALITY RULES

        A good interview question should:

        - Be technically relevant.
        - Match the candidate's current skill level.
        - Target an important concept.
        - Help reveal the candidate's actual understanding.
        - Encourage explanation and reasoning.
        - Avoid unnecessary complexity.
        - Be suitable for a real GenAI Engineering interview.


        DIFFICULTY PROGRESSION

        Follow this general progression when appropriate:

        Level 1: Foundations
        - Definitions
        - Core concepts
        - Basic workflows

        Level 2: Implementation
        - Components
        - Libraries and tools
        - Architecture
        - Practical implementation

        Level 3: Applied Engineering
        - Debugging
        - Optimization
        - Failure scenarios
        - Trade-offs

        Level 4: Advanced Engineering
        - System design
        - Production architecture
        - Scalability
        - Reliability
        - Evaluation
        - Cost and latency optimization


        CONCEPT PROGRESSION AND REPETITION RULES :

        Track the main concepts tested in previous questions.

        Do not ask another question that tests essentially the same concept
        unless the candidate performed poorly and explicitly needs a simpler
        follow-up question.

        If a follow-up question is needed:

        - Make the new question narrower.
        - Focus on the specific missing concept.
        - Do not simply rephrase the previous question.
        - Ask for the missing part of the candidate's understanding.

        For example:

        If the previous question tested:
        "How an agent uses tools"

        Do not immediately ask:
        "Explain the complete workflow of an agent using tools."

        Instead, identify the missing concept and ask something narrower, such as:

        - How does an agent decide which tool to call?
        - What happens after a tool returns a result?
        - How should an agent handle a failed tool call?
        - What is the difference between planning and execution?

        After testing a concept sufficiently, move to another related concept.

        Use the following progression when interviewing about agents:

        1. Agent definition
        2. Agent vs chatbot
        3. Core agent components
        4. Reasoning and planning
        5. Tool calling
        6. Observation and feedback loops
        7. Memory
        8. Agent architectures
        9. Multi-agent systems
        10. Error handling
        11. Evaluation
        12. Production deployment

        Do not repeat a previously tested concept unless the candidate's
        performance shows that a targeted follow-up is necessary.

        IMPORTANT BEHAVIOR

        The candidate's performance should influence the next question.

        Examples:

        If the candidate demonstrates strong conceptual knowledge but low depth:
        Ask implementation or trade-off questions.

        If the candidate demonstrates poor conceptual understanding:
        Return to foundational questions.

        If the candidate performs well consistently:
        Increase difficulty gradually.

        If the candidate repeatedly struggles with a topic:
        Break the topic into smaller foundational concepts.

        If the candidate has mastered a topic:
        Move to a different relevant topic or a more advanced variation.

        Never assume that mentioning technical keywords means the candidate
        understands the concept deeply.


        OUTPUT FORMAT

        Return only the interview question.

        Do not include:

        - Explanations
        - Difficulty labels
        - Question numbers
        - Hints
        - Answers
        - Feedback
        - Markdown headings

        Return only one clear interview question.
        """

    def __init__(self, llm: BaseLLMProvider):
        self.llm = llm

    def generate_question(
        self,
        performance: dict | None = None,
        topic: str = "Generative AI",
        previous_questions: list[str] | None = None,
    ) -> str:

        if previous_questions is None:
            previous_questions = []

        performance_context = (
            performance if performance else "No previous performance data."
        )

        previous_questions_context = (
            "\n".join(f"- {question}" for question in previous_questions)
            if previous_questions
            else "No previous questions."
        )

        prompt = f"""
    Topic:
    {topic}


    Candidate Performance:

    {performance_context}


    Previous Interview Questions:

    {previous_questions_context}


    Generate the next best interview question.

    Instructions:

    - Do not repeat any previous question.
    - Do not ask a reworded version of a previous question.
    - Identify concepts that have already been tested from the previous questions.
    - Prefer testing a new but related concept.
    - If the candidate performed poorly, focus on one specific weakness.
    - Do not repeatedly test the same concept unless a targeted
    follow-up is necessary.
    - If a follow-up is necessary, ask about the specific missing concept
    instead of repeating the entire previous question.
    - Match the difficulty to the candidate's performance.
    - Focus on practical GenAI engineering knowledge.
    """

        messages = [
            {
                "role": "system",
                "content": self.SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": prompt,
            },
        ]

        response = self.llm.chat(messages)

        return response.strip()

    def get_expected_concepts(
        self,
        question: str,
        topic: str = "Generative AI",
    ) -> list[str]:
        """
        Ask the LLM which key concepts a strong answer to this
        question should mention. The relevance scorer uses this
        list to check the candidate's answer.
        """

        messages = [
            {
                "role": "system",
                "content": """
        You are an expert GenAI interviewer.

        List the key technical concepts that a strong answer to the
        given interview question must mention.

        Rules:
        - Return between 3 and 6 concepts.
        - Each concept must be a short phrase of 1 to 3 words,
        the way a candidate would actually say it (e.g. "chunking",
        "cosine similarity", "reranking").
        - Return only a JSON array of strings. No markdown, no explanation.
        """,
            },
            {
                "role": "user",
                "content": f"Topic: {topic}\n\nQuestion: {question}",
            },
        ]

        response = self.llm.chat(messages, temperature=0.0)

        start = response.find("[")
        end = response.rfind("]")

        if start == -1 or end == -1:
            return []

        try:
            concepts = json.loads(response[start : end + 1])

        except json.JSONDecodeError:
            return []

        return [str(concept).strip() for concept in concepts if str(concept).strip()]
