"""Checkpointer wiring for persistent chat conversations."""

# Standard library
import uuid
from inspect import signature

# Third-party
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from esdc.chat.query_classifier import (
    KnowledgeRequest,
    QueryClassification,
    QueryType,
    RoutePlan,
    RoutingDecision,
)


def create_checkpointer() -> MemorySaver:
    """Create an in-memory checkpointer for conversation persistence.

    This creates a new MemorySaver instance. For persistent conversations
    across sessions, you'd want to use a persistent checkpointer like
    SQLiteSaver or PostgreSQLSaver.
    """
    # Older checkpoint releases predate strict MessagePack deserialization.
    if "allowed_msgpack_modules" not in signature(JsonPlusSerializer).parameters:
        return MemorySaver()
    return MemorySaver(
        serde=JsonPlusSerializer(
            allowed_msgpack_modules=(
                QueryType,
                QueryClassification,
                KnowledgeRequest,
                RoutingDecision,
                RoutePlan,
            )
        )
    )


def create_thread_id() -> str:
    """Create a new unique thread ID for a conversation session."""
    return f"esdc-{uuid.uuid4().hex[:8]}"


def get_thread_config(thread_id: str) -> dict:
    """Get the config dict for a thread ID.

    Args:
        thread_id: The thread/conversation ID

    Returns:
        Config dict for LangGraph
    """
    return {
        "configurable": {
            "thread_id": thread_id,
            "checkpoint_ns": "esdc_chat",
        }
    }
