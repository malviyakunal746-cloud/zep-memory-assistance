"""Thin, testable helpers around the Zep client (user, session, facts)."""

import uuid
from typing import List, Tuple

from zep_cloud import FactRatingExamples, FactRatingInstruction
from zep_cloud.errors import NotFoundError

FACT_RATING_INSTRUCTION = (
    "Rate facts by relevance and utility. Highly relevant facts directly impact "
    "the user's current needs or represent core preferences that affect multiple "
    "interactions. Low relevance facts are incidental details that rarely "
    "influence future conversations or decisions."
)
FACT_RATING_EXAMPLES = FactRatingExamples(
    high="The user is developing a Python application using the Streamlit framework.",
    medium="The user prefers dark mode interfaces when available.",
    low="The user mentioned it was raining yesterday.",
)


def ensure_user(zep, user_id: str, first_name: str, last_name: str) -> bool:
    """Return True if the user already existed, otherwise create it and return False."""
    try:
        zep.user.get(user_id)
        return True
    except NotFoundError:
        zep.user.add(
            user_id=user_id,
            first_name=first_name,
            last_name=last_name,
            fact_rating_instruction=FactRatingInstruction(
                instruction=FACT_RATING_INSTRUCTION,
                examples=FACT_RATING_EXAMPLES,
            ),
        )
        return False


def open_session(zep, user_id: str) -> str:
    """Create a fresh Zep session for the user and return its id."""
    session_id = str(uuid.uuid4())
    zep.memory.add_session(user_id=user_id, session_id=session_id)
    return session_id


def start(zep, user_id: str, first_name: str, last_name: str) -> Tuple[str, bool]:
    """ensure_user + open_session. Returns (session_id, user_existed)."""
    existed = ensure_user(zep, user_id, first_name, last_name)
    return open_session(zep, user_id), existed


def list_facts(zep, user_id: str) -> List:
    """All facts Zep currently holds about the user, highest rating first."""
    facts = zep.user.get_facts(user_id).facts or []
    return sorted(facts, key=lambda f: (f.rating or 0), reverse=True)


def delete_fact(zep, fact_uuid: str) -> None:
    zep.memory.delete_fact(fact_uuid)


def forget_user(zep, user_id: str) -> None:
    """Permanently delete the user and all their memory in Zep."""
    zep.user.delete(user_id)
