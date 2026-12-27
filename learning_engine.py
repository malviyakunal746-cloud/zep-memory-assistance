
import json
import re
import requests

OLLAMA = "http://127.0.0.1:11434/api/chat"
MODEL = "qwen3:4b"


def extract_memories(user_message):
    """
    Extract only useful, explicitly stated, non-sensitive facts
    from the user's latest message.
    """

    if not user_message or len(user_message.strip()) < 12:
        return []

    system_prompt = """
You are a conservative memory extraction engine.

Read the user's message and extract at most 3 useful facts.

Only extract information that the USER explicitly states as true
about themselves or their ongoing work.

Allowed categories:
- goal
- preference
- project
- learning
- background

Rules:
- Never turn a question into a personal fact.
- Never treat an example or hypothetical statement as a real fact.
- Never infer skills from merely asking about a topic.
- Never invent or strengthen a statement.
- Do not extract temporary or trivial details.
- Do not extract passwords, account details, financial information,
  medical information, or other sensitive personal information.
- Keep each memory short, factual and faithful to the user's words.
- If there is no useful fact, return an empty list.

Return ONLY valid JSON in this exact format:
{
  "memories": [
    {
      "content": "The user wants to learn Python.",
      "category": "learning"
    }
  ]
}
"""

    try:
        response = requests.post(
            OLLAMA,
            json={
                "model": MODEL,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message}
                ],
                "stream": False,
                "think": False,
                "options": {"temperature": 0.1}
            },
            timeout=90
        )

        response.raise_for_status()

        raw = response.json().get("message", {}).get("content", "")
        raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
        raw = re.sub(r"```(?:json)?", "", raw).replace("```", "").strip()

        start = raw.find("{")
        end = raw.rfind("}")

        if start == -1 or end == -1:
            return []

        data = json.loads(raw[start:end + 1])
        candidates = data.get("memories", [])

        allowed_categories = {
            "goal", "preference", "project", "learning", "background"
        }

        cleaned = []

        for item in candidates:
            if not isinstance(item, dict):
                continue

            content = str(item.get("content", "")).strip()
            category = str(item.get("category", "background")).lower()

            if not content or len(content) < 8 or len(content) > 240:
                continue

            if category not in allowed_categories:
                category = "background"

            cleaned.append({
                "content": content,
                "category": category
            })

        return cleaned[:3]

    except Exception:
        # Memory extraction must never interrupt the chat.
        return []


def select_relevant_memories(user_message, memories, limit=8):
    """
    Simple local keyword matching.
    No external embedding service required.
    """

    words = set(
        re.findall(r"[a-zA-Z0-9]{3,}", user_message.lower())
    )

    scored = []

    for memory_id, content, category in memories:
        memory_words = set(
            re.findall(r"[a-zA-Z0-9]{3,}", content.lower())
        )

        score = len(words.intersection(memory_words))

        if score > 0:
            scored.append((score, memory_id, content, category))

    scored.sort(key=lambda item: item[0], reverse=True)

    if scored:
        return [
            (memory_id, content, category)
            for _, memory_id, content, category in scored[:limit]
        ]

    # If no keyword match, provide a few recent memories as general context.
    return [
        (memory_id, content, category)
        for memory_id, content, category in memories[:min(3, limit)]
    ]
