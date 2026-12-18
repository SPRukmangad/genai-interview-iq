import json
import time

from groq import APIStatusError, Groq, RateLimitError

from config.settings import settings

_client: Groq | None = None


def groq_client() -> Groq:
    global _client

    if _client is None:
        if not settings.groq_api_key:
            raise ValueError("GROQ_API_KEY is not set. Add it to your .env file.")

        _client = Groq(api_key=settings.groq_api_key)

    return _client


def chat(
    messages: list[dict],
    model: str,
    temperature: float = 0.7,
    json_mode: bool = False,
    max_tokens: int = 1200,
) -> str:
    """
    One chat completion with graceful degradation:

    - gpt-oss models are reasoning models; reasoning_effort="low"
      keeps the conversation fast.
    - On a rate limit (free tier), fall back to the next model
      instead of failing the interview.
    """

    models = [model] + [m for m in settings.fallback_models if m != model]
    last_error = None

    for attempt_model in models:
        kwargs = {
            "model": attempt_model,
            "messages": messages,
            "temperature": temperature,
            "max_completion_tokens": max_tokens,
        }

        if attempt_model.startswith("openai/gpt-oss"):
            kwargs["reasoning_effort"] = "low"

        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        try:
            started = time.time()
            response = groq_client().chat.completions.create(**kwargs)
            print(f"[llm] {attempt_model} {time.time() - started:.1f}s "
                  f"({response.usage.total_tokens if response.usage else '?'} tokens)")
            return (response.choices[0].message.content or "").strip()

        except RateLimitError as error:
            last_error = error
            print(f"[llm] rate limited on {attempt_model}, trying next model")
            time.sleep(1)

        except APIStatusError as error:
            last_error = error
            print(f"[llm] {attempt_model} failed: {error.status_code}")

    raise RuntimeError(f"All models failed: {last_error}")


def chat_json(messages: list[dict], model: str, temperature: float = 0.2, max_tokens: int = 2500) -> dict:
    """
    Chat that must return a JSON object. Tolerates text around the JSON.
    """

    text = chat(messages, model=model, temperature=temperature, json_mode=True, max_tokens=max_tokens)

    start, end = text.find("{"), text.rfind("}")

    if start == -1 or end == -1:
        raise ValueError(f"No JSON in model response: {text[:200]}")

    return json.loads(text[start : end + 1])
