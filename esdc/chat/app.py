"""Chat application entrypoint: CLI, streaming, and API glue."""
# esdc/chat/app.py

# Standard library
import asyncio
import json
import logging
from collections.abc import AsyncGenerator, Iterator
from contextlib import contextmanager
from datetime import datetime
from logging.handlers import RotatingFileHandler
from typing import Any

# Third-party
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from langgraph.checkpoint.base import BaseCheckpointSaver
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal
from textual.widgets import TextArea

from esdc.chat.evidence import citation_label, unique_sources
from esdc.chat.media import extract_image_urls
from esdc.chat.tool_registry import canonical_tool_name, display_tool_name
from esdc.chat.widgets import (  # noqa: F401 (re-exported for tests/back-compat)
    ChatInput,
    ChatMessage,
    ChatPanel,
    ContextHealth,
    ContextPanel,
    ConversationTitle,
    Footer,
    ResultsPanel,
    SQLPanel,
    StatusBar,
    ThinkingIndicator,
    ToolTimeline,
)
from esdc.configs import Config
from esdc.logging_utils import log_level, parse_size

logger = logging.getLogger("esdc.chat")


@contextmanager
def chat_logging() -> Iterator[None]:
    """Keep terminal logging local to a running `esdc chat` command."""
    config = Config.get_logging_config()
    level = log_level(str(config.get("chat", {}).get("level", "WARNING")))
    options = config.get("file", {})
    handler: logging.Handler
    if level > logging.CRITICAL or not options.get("enabled", True):
        handler = logging.NullHandler()
    else:
        directory = Config.get_config_dir() / "logs"
        directory.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            directory / "esdc_chat.log",
            maxBytes=parse_size(options.get("max_size") or "10MB"),
            backupCount=options.get("backup_count", 5),
            encoding="utf-8",
        )
        handler.setLevel(level)
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
        )

    previous = logger.handlers, logger.propagate, logger.level
    libraries = [logging.getLogger(name) for name in ("httpcore", "markdown_it")]
    levels = {lib: lib.level for lib in libraries}
    try:
        logger.handlers = [handler]
        logger.propagate = False
        logger.setLevel(level)
        for lib in libraries:
            lib.setLevel(max(lib.getEffectiveLevel(), logging.WARNING))
        yield
    finally:
        logger.handlers, logger.propagate, old_level = previous
        logger.setLevel(old_level)
        for lib, old_level in levels.items():
            lib.setLevel(old_level)
        handler.close()


MAX_QUERY_HISTORY = 5
TOOLS_LIST = ["execute_sql", "get_schema", "list_tables"]

_DOCUMENT_READERS = {
    "read_document",
    "read_document_pages",
    "read_document_section",
    "search_within_document",
}


class ESDCChatApp(App):
    """Main ESDC chat application."""

    CSS = """
    /* ===== Minimalist Clean UI - Applied UX Laws =====
       Occam's Razor: Simplest effective design
       Hick's Law: Minimize cognitive load
       Law of Prägnanz: Simple, clear visual hierarchy
       Aesthetic-Usability: Clean = usable
    ================================================================ */

    Screen {
        layout: vertical;
        background: $background;
    }

    #main-content {
        layout: horizontal;
        height: 1fr;
        width: 100%;
        padding: 0;
    }

    #chat-area {
        width: 3fr;
        height: 100%;
        border: none;
        background: $background;
        padding: 0;
    }

    #context-panel {
        width: 1fr;
        height: 100%;
        border-left: solid $surface;
        background: $surface;
        padding: 0;
        overflow: hidden;
    }

    StatusBar {
        height: 1;
        padding: 0 2;
        color: $text-muted;
        background: $background;
        border-top: solid $surface;
    }

    ChatPanel {
        height: 100%;
        width: 100%;
        padding: 1;
        scrollbar-gutter: stable;
    }

    .placeholder {
        color: $text-muted;
        text-style: italic;
        text-align: center;
        padding: 2;
    }

    /* Content widgets for sections */
    .sql-content, .results-content, .schema-content {
        padding: 1 1;
        color: #ffffff;
        background: transparent;
        text-style: bold;
    }

    .sql-content {
        color: #5dade2;
    }

    .results-content {
        color: #ffffff;
    }

    .schema-content {
        color: #a0a0a0;
    }

    /* ===== Thinking Indicator - Subtle ===== */
    ThinkingIndicator {
        padding: 1 2;
        margin: 1 0;
        background: transparent;
        border: none;
    }

    /* ===== SQL & Results Panels - Clean ===== */
    SQLPanel {
        width: 100%;
        height: 1fr;
        border: none;
        padding: 1;
        background: transparent;
    }

    ResultsPanel {
        width: 100%;
        height: 1fr;
        border: none;
        padding: 1;
        background: transparent;
    }

    /* ===== Footer & Input - Clear Chat Bar ===== */
    Footer {
        height: auto;
        padding: 1 2;
        background: $background;
        border-top: solid $surface;
    }

    /* TextArea Chat Input - Plain styling, no color box */
    .chat-input {
        height: 3;
        min-height: 3;
        max-height: 10;
        width: 100%;
        /* No border, no background - completely plain */
    }

    .chat-input TextArea {
        height: 100%;
        width: 100%;
        /* No special styling */
    }
    """

    BINDINGS = [
        Binding("ctrl+h", "toggle_context_panel", "Toggle Panel"),
        Binding("ctrl+l", "toggle_sql_section", "Toggle SQL"),
        Binding("ctrl+r", "toggle_results_section", "Toggle Results"),
        Binding("ctrl+e", "toggle_all_sections", "Toggle All"),
        Binding("ctrl+shift+s", "save_screenshot", "Save Screenshot"),
        Binding("ctrl+o", "open_image", "Open Image"),
        Binding("escape", "cancel_query", "Cancel"),
    ]

    def __init__(self):
        """Initialize the ESDC chat application."""
        super().__init__()
        self.chat_panel: ChatPanel | None = None
        self._context_panel: ContextPanel | None = None
        self.status_bar: StatusBar | None = None
        self.user_input: ChatInput | None = None
        self._agent: Runnable | None = None
        self._llm: BaseChatModel | None = None
        self._checkpointer: BaseCheckpointSaver | None = None
        self._thread_id: str = "esdc-default"
        self._message_count: int = 0
        self._cancelled: bool = False
        self._token_count: int = 0
        self._token_count_exact: bool = False
        self._context_length: int = 4096
        self._provider_name: str = ""
        self._provider_type: str = ""
        self._model_name: str = ""
        self._base_url: str = ""
        self._config_error: str | None = None
        self._system_prompt: str = ""
        self._context_panel_visible: bool = True
        self._context_metadata: dict | None = None
        self._compaction_notified: bool = False

        # Queue-based streaming infrastructure
        self._event_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._streaming_message: ChatMessage | None = None
        self._thinking_indicator: ThinkingIndicator | None = None
        self._accumulated_content: str = ""
        self._render_dirty: bool = False
        self._conversation_title: str = ""
        self._title_generated: bool = False
        self._last_image_url: str | None = None

    def compose(self) -> ComposeResult:
        """Compose the main application layout."""
        # Main horizontal split container
        chat = ChatPanel()
        chat.id = "chat-area"

        ctx = ContextPanel()
        ctx.id = "context-panel"

        main = Horizontal(chat, ctx)
        main.id = "main-content"

        yield main
        yield Footer()

    def on_mount(self) -> None:
        """Handle application mount event."""
        # Get the chat panel and context panel from compose
        self.chat_panel = self.query_one("#chat-area", ChatPanel)
        self._context_panel = self.query_one("#context-panel", ContextPanel)

        # Get input and status bar from Footer
        footer = self.query_one(Footer)
        self.user_input = footer.user_input
        self.status_bar = footer.status_bar
        self.user_input.focus()

        from esdc.configs import Config
        from esdc.model_settings import ModelConfigurationRequired

        # Initialize config if not exists (creates directory and default config)
        Config.init_config()

        try:
            resolved = Config.resolve_model_task("chat")
        except ModelConfigurationRequired as exc:
            self._config_error = str(exc)
            resolved = None
        else:
            self._config_error = None

        if resolved is not None and resolved.primary is not None:
            primary = resolved.primary
            self._provider_name = primary.connection
            self._model_name = primary.model
            self._provider_type = str(primary.provider.get("provider_type") or "")
            self._base_url = str(primary.provider.get("base_url") or "")

            from esdc.providers import get_provider

            provider = get_provider(self._provider_type)
            if provider:
                # Use static fallback; dynamic resolution from the provider API
                # happens later inside the agent pipeline when the LLM instance
                # is already available (see _detect_context_length / agent_node).
                self._context_length = provider.get_context_length(primary.model)
        self._system_prompt = ""
        try:
            from esdc.chat.prompts import get_system_prompt

            self._system_prompt = get_system_prompt()
        except Exception as exc:
            logger.debug("Failed to load system prompt for token panel: %s", exc)

        # Log context length
        logger.info(
            f"📊 Context length: {self._model_name} = {self._context_length:,} tokens"
        )

        # Set up timer to consume events from queue (runs every 50ms)
        self.set_interval(0.05, self._consume_events)
        self.set_interval(0.1, self._flush_stream_render)

        self._set_status()

        self._init_agent()

    def _set_status(self, tool_status: str = "") -> None:
        """Update the status bar with current session state."""
        if self.status_bar:
            self.status_bar.set_status(
                model_name=self._model_name,
                thread_id=self._thread_id,
                token_count=self._token_count,
                context_length=self._context_length,
                tool_status=tool_status,
                exact=self._token_count_exact,
            )

    def _init_agent(self) -> None:
        """Initialize the LLM and agent."""
        from esdc.chat.agent import create_agent
        from esdc.chat.memory import create_checkpointer, create_thread_id
        from esdc.configs import Config
        from esdc.model_settings import ModelConfigurationRequired
        from esdc.providers import create_llm_from_resolved_task

        try:
            from esdc.phoenix import setup_phoenix_tracing

            setup_phoenix_tracing()
        except ImportError:
            logger.debug("Phoenix dependencies not available, skipping tracing")

        try:
            resolved = Config.resolve_model_task("chat")
        except ModelConfigurationRequired as exc:
            self.display_message("system", f"Error: {exc}")
            return

        if resolved.mode != "model" or resolved.primary is None:
            message = self._config_error or (
                "Error: No provider configured. Run 'esdc configs' first."
            )
            self.display_message("system", message)
            return

        self._llm = create_llm_from_resolved_task(resolved)
        self._checkpointer = create_checkpointer()
        self._agent = create_agent(
            self._llm,
            checkpointer=self._checkpointer,
            context_length=self._context_length,
        )
        self._thread_id = create_thread_id()

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        """Auto-expand TextArea based on content lines."""
        if not self.user_input:
            return

        # Calculate required height based on number of lines
        line_count = self.user_input.text.count("\n") + 1
        new_height = min(max(line_count + 1, 3), 10)  # Min 3, Max 10

        # Update height if changed
        if self.user_input.styles.height != new_height:
            self.user_input.styles.height = new_height

    def _handle_slash_command(self, text: str) -> bool:
        """Handle /commands typed into the chat input. Returns True if handled."""
        if not text.startswith("/"):
            return False

        command = text.split()[0].lower()

        if command == "/new":
            from esdc.chat.memory import create_thread_id

            self._thread_id = create_thread_id()
            self._token_count = 0
            self._token_count_exact = False
            self._context_metadata = None
            self._compaction_notified = False
            self._conversation_title = ""
            self._title_generated = False
            if self.chat_panel:
                self.chat_panel.remove_children()
            if self._context_panel:
                try:
                    self._context_panel.timeline.reset()
                    self._context_panel.sql_panel.set_sql("")
                    self._context_panel.results_panel.set_results("")
                    self._context_panel.context_health.reset()
                    self._context_panel.update_conversation_title("New Conversation")
                except Exception:
                    logger.debug("panel reset failed", exc_info=True)
            self._set_status()
            self.display_message("system", "New conversation started.")
            return True

        if command == "/help":
            self.display_message(
                "system",
                "Commands: /new — start a new conversation · /help — this list",
            )
            return True

        self.display_message("system", f"Unknown command: {command} — try /help")
        return True

    def on_chat_input_submitted(self, event: ChatInput.Submitted) -> None:
        """Handle message submission from ChatInput."""
        if not self.user_input:
            return

        user_input = self.user_input.text.strip()
        if not user_input:
            return

        if self._handle_slash_command(user_input):
            self.user_input.text = ""
            return

        # Generate conversation title on first query (in background)
        if not self._title_generated and self._llm:
            self._title_generated = True
            asyncio.create_task(self._generate_and_set_title(user_input, self._llm))

        logger.info("User input submitted: %d characters", len(user_input))
        self.display_message("user", user_input)

        # Clear the input and reset height
        self.user_input.text = ""
        self.user_input.styles.height = 3
        self._cancelled = False

        if not self._agent:
            logger.error("Agent not initialized")
            self.display_message("ai", "Error: Agent not initialized")
            return

        # Reset the tool timeline for the new turn
        if self._context_panel:
            try:
                self._context_panel.timeline.reset()
            except Exception:
                logger.debug("timeline reset failed", exc_info=True)

        # Create streaming AI message
        self._streaming_message = ChatMessage("ai", "")
        self._accumulated_content = ""

        if self.chat_panel:
            self.chat_panel.mount(self._streaming_message)
            self._streaming_message.scroll_visible()
            # Scroll to bottom when mounting new AI message (after DOM update)
            chat_panel = self.chat_panel
            self.call_after_refresh(
                lambda: chat_panel.scroll_end(animate=False, immediate=True)
            )

        # Start background streaming task (NON-blocking)
        self._set_status("⏳ thinking…")
        asyncio.create_task(self._stream_in_background(user_input))
        logger.info("🚀 Started background streaming task")

    async def _stream_in_background(self, user_input: str) -> None:
        """Run agent streaming in background, post events to queue."""
        logger.info("=" * 60)
        logger.info("🚀 QUERY START")
        logger.info("=" * 60)

        try:
            async for chunk in self._stream_response(user_input):
                if self._cancelled:
                    await self._event_queue.put(
                        {"type": "complete", "success": False, "error": "Cancelled"}
                    )
                    return
                await self._event_queue.put(chunk)

            # Signal completion
            await self._event_queue.put({"type": "complete", "success": True})
            logger.info("Query completed successfully")

        except Exception as e:
            logger.exception(f"Query failed with error: {e}")
            await self._event_queue.put(
                {"type": "complete", "success": False, "error": str(e)}
            )
        finally:
            # Reset tool status after streaming completes
            if self._context_panel:
                self._context_panel.reset_tool_status()

    async def _generate_and_set_title(self, user_input: str, llm: Any) -> None:
        """Generate conversation title in background and update UI."""
        try:
            from esdc.chat.agent import generate_conversation_title

            title = await generate_conversation_title(llm, user_input)
            self._conversation_title = title

            # Update context panel from main thread
            if self._context_panel:
                self._context_panel.update_conversation_title(title)
        except Exception as e:
            logger.debug(f"Failed to generate conversation title: {e}")
            # Fallback: use first 50 chars of query
            if len(user_input) > 50:
                self._conversation_title = user_input[:47] + "..."
            else:
                self._conversation_title = user_input
            if self._context_panel:
                self._context_panel.update_conversation_title(self._conversation_title)

    def _consume_events(self) -> None:
        """Consume events from queue in main thread (called by timer every 50ms)."""
        try:
            # Process up to 10 events per tick to avoid blocking
            for _ in range(10):
                try:
                    chunk = self._event_queue.get_nowait()
                    self._handle_stream_chunk(chunk)
                except asyncio.QueueEmpty:
                    break
        except Exception as e:
            logger.error(f"Error consuming events: {e}")

    def _flush_stream_render(self) -> None:
        """Render accumulated stream content at most 10x/sec."""
        if not self._render_dirty or not self._streaming_message:
            return
        self._render_dirty = False
        self._streaming_message.update(self._accumulated_content)
        if self.chat_panel:
            self.chat_panel.scroll_end(animate=False)

    def _handle_stream_chunk(self, chunk: dict[str, Any]) -> None:
        """Process a single chunk and update UI."""
        chunk_type = chunk.get("type", "unknown")

        if chunk_type == "reasoning_token":
            content = chunk.get("content", "")
            if not content:
                return
            if self._thinking_indicator is None and self.chat_panel:
                self._thinking_indicator = ThinkingIndicator()
                self.chat_panel.mount(self._thinking_indicator)
            if self._thinking_indicator:
                self._thinking_indicator.append_reasoning(content)

        elif chunk_type == "token":
            if self._thinking_indicator and not self._thinking_indicator._done:
                self._thinking_indicator.mark_done()
            token = chunk.get("content", "")
            if token and self._streaming_message:
                self._accumulated_content += token
                self._render_dirty = True

        elif chunk_type == "message":
            content = chunk.get("content", "")
            if content and not self._accumulated_content:
                self._accumulated_content = content
                if self._streaming_message:
                    self._render_dirty = True
            # Keep display labels out of conversation history and token counts.
            labels = [
                label
                for label in chunk.get("citations", [])
                if label not in self._accumulated_content
            ]
            if labels and self._streaming_message:
                self._accumulated_content += "\n\nDokumen yang dibaca: " + " ".join(
                    f"`{label}`" for label in labels[:12]
                )
                if len(labels) > 12:
                    self._accumulated_content += f" (+{len(labels) - 12})"
                self._render_dirty = True

        elif chunk_type == "tool_call":
            tool_name = display_tool_name(chunk.get("tool", ""))
            tool_args = chunk.get("args", {})

            sql_query = ""
            if isinstance(tool_args, dict):
                sql_query = tool_args.get("query", "")
            elif isinstance(tool_args, str):
                try:
                    parsed = json.loads(tool_args)
                    sql_query = parsed.get("query", "")
                except (json.JSONDecodeError, TypeError):
                    pass

            logger.info(
                "🛠️ TOOL_CALL: name=%s, sql_len=%d",
                tool_name,
                len(sql_query) if sql_query else 0,
            )

            if self._context_panel and tool_name:
                try:
                    self._context_panel.timeline.start_tool(tool_name)
                except Exception:
                    logger.debug("timeline start failed", exc_info=True)
            self._set_status(f"⏳ {tool_name}")

        elif chunk_type == "tool_result":
            result = chunk.get("result", "")
            tool_name = display_tool_name(chunk.get("tool", ""))

            logger.info(
                "[TOOL] TOOL_RESULT: tool=%s, result_len=%d",
                tool_name,
                len(result),
            )

            if self._context_panel and tool_name:
                try:
                    self._context_panel.timeline.finish_tool(tool_name)
                except Exception:
                    logger.debug("timeline finish failed", exc_info=True)
            self._set_status("⏳ thinking…")

            sql = chunk.get("sql", "")
            if canonical_tool_name(tool_name) in {"execute_sql", "simple_data_query"}:
                extracted_sql = sql
                if not extracted_sql and result:
                    try:
                        parsed = json.loads(result)
                        if isinstance(parsed, dict):
                            extracted_sql = parsed.get("sql", "") or ""
                    except (json.JSONDecodeError, TypeError):
                        pass
                if self._context_panel:
                    try:
                        if extracted_sql:
                            self._context_panel.sql_panel.set_sql(extracted_sql)
                        if result:
                            self._context_panel.results_panel.set_results(result)
                    except Exception:
                        logger.debug("panel wiring failed", exc_info=True)

        elif chunk_type == "context_metadata":
            metadata = chunk.get("metadata")
            # Only update if compaction occurred (don't overwrite with non-compaction)
            if metadata and metadata.get("was_compacted"):
                self._context_metadata = metadata
                if not self._compaction_notified:
                    self._compaction_notified = True
                    self.display_message(
                        "system",
                        "Context compacted — older turns are now summarized. "
                        "For unrelated topics, /new gives a fresh start.",
                    )

        elif chunk_type == "messages_state":
            messages = chunk.get("messages", [])
            if messages:
                from esdc.chat.token_counter import resolve_context_tokens

                self._token_count, self._token_count_exact = resolve_context_tokens(
                    messages,
                    system_prompt=self._system_prompt,
                    provider_type=self._provider_type,
                    model=self._model_name,
                    base_url=self._base_url,
                )
                self._set_status()
                message_count = chunk.get("message_count", len(messages))
                if self._context_panel:
                    try:
                        self._context_panel.context_health.update_health(
                            self._token_count,
                            self._context_length,
                            message_count,
                            compacted=bool(
                                self._context_metadata
                                and self._context_metadata.get("was_compacted")
                            ),
                            exact=self._token_count_exact,
                        )
                    except Exception:
                        logger.debug("context health update failed", exc_info=True)

        elif chunk_type == "token_usage":
            # DEPRECATED: messages_state provides more accurate token count
            # Keep for backward compatibility with older agent versions
            pass

        elif chunk_type == "complete":
            success = chunk.get("success", True)
            error = chunk.get("error")

            # Clear the inference-in-progress indicator now that the turn
            # is done.
            self._set_status()

            # Force a final render of any pending accumulated content before
            # resetting streaming state.
            self._flush_stream_render()

            if success:
                for url in extract_image_urls(self._accumulated_content):
                    self._last_image_url = url
                    self.display_message(
                        "system", f"🖼 Image saved: {url} — press ctrl+o to open"
                    )

            if not success and error and self._streaming_message:
                self._streaming_message.update(f"Error: {error}")

            # Final scroll to bottom after streaming completes (critical fix)
            if self.chat_panel:
                self.chat_panel.scroll_end(animate=False)

            # Reset state
            self._streaming_message = None
            self._thinking_indicator = None
            self._accumulated_content = ""

    async def _stream_response(
        self, user_input: str
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Adapt shared astream_agent_events into UI chunks."""
        from langchain_core.messages import HumanMessage, ToolMessage
        from langchain_core.runnables import RunnableConfig

        import esdc.chat.event_streamer as event_streamer

        if not self._agent:
            return

        config = RunnableConfig(
            configurable={
                "thread_id": self._thread_id,
                "checkpoint_ns": "esdc_chat",
            },
            recursion_limit=event_streamer.DEFAULT_RECURSION_LIMIT,
        )

        tracked_messages: list[Any] = [HumanMessage(content=user_input)]
        pending_sql: dict[str, str] = {}
        citations: dict[str, None] = {}

        async for event in event_streamer.astream_agent_events(
            self._agent, [HumanMessage(content=user_input)], config=config
        ):
            etype = event.get("type")

            if etype == "token":
                yield {"type": "token", "content": event.get("content", "")}

            elif etype == "reasoning_token":
                yield {
                    "type": "reasoning_token",
                    "content": event.get("content", ""),
                }

            elif etype == "message_complete":
                ai_message = event.get("ai_message")
                if ai_message is None:
                    continue
                tracked_messages.append(ai_message)
                tool_calls = getattr(ai_message, "tool_calls", None) or []
                for tc in tool_calls:
                    args = tc.get("args", {}) or {}
                    tool = canonical_tool_name(tc.get("name", ""))
                    if tool == "execute_sql" and isinstance(args, dict):
                        pending_sql[tc.get("id") or ""] = args.get("query", "")
                    yield {
                        "type": "tool_call",
                        "tool": tc.get("name", ""),
                        "args": args,
                    }
                if not tool_calls:
                    content = str(ai_message.content or "")
                    if content:
                        yield {
                            "type": "message",
                            "content": content,
                            **({"citations": list(citations)} if citations else {}),
                        }
                yield {
                    "type": "messages_state",
                    "messages": list(tracked_messages),
                    "message_count": len(tracked_messages),
                }

            elif etype == "tool_result":
                tool_call_id = event.get("tool_call_id") or ""
                result = str(event.get("result", ""))
                refs = event.get("model_sources", event.get("sources", []))
                if (
                    canonical_tool_name(event.get("tool_name", "")) in _DOCUMENT_READERS
                    and event.get("status", "success") == "success"
                    and event.get("evidence_status", "success")
                    in {"ok", "success", "partial"}
                ):
                    for ref in unique_sources(refs):
                        if ref.get("doc_id") and ref.get("quote_sha256"):
                            citations[citation_label(ref)] = None
                tracked_messages.append(
                    ToolMessage(
                        content=event.get("model_result", result),
                        name=event.get("tool_name"),
                        tool_call_id=tool_call_id,
                        status=event.get("status", "success"),
                        response_metadata={"sources": refs},
                    )
                )
                yield {
                    "type": "tool_result",
                    "tool": event.get("tool_name", ""),
                    "result": result,
                    **({"sources": event["sources"]} if event.get("sources") else {}),
                    "sql": pending_sql.pop(tool_call_id, ""),
                }

            elif etype == "context_metadata":
                yield {
                    "type": "context_metadata",
                    "metadata": event.get("metadata"),
                }

            elif etype == "recursion_error":
                yield {
                    "type": "message",
                    "content": (
                        "The agent hit its step limit for this question: "
                        f"{event.get('message', 'recursion limit exceeded')}. "
                        "Try a more specific question."
                    ),
                }

    def display_message(self, role: str, content: str) -> None:
        """Display a message in the chat panel."""
        if self.chat_panel:
            self.chat_panel.add_message(role, content)
            self._message_count += 1

    def action_cancel_query(self) -> None:
        """Cancel the current query."""
        self._cancelled = True
        self.notify("Query cancelled")

    def action_toggle_context_panel(self) -> None:
        """Toggle context panel visibility."""
        self._context_panel_visible = not self._context_panel_visible

        context_panel = self.query_one("#context-panel")
        chat_area = self.query_one("#chat-area")

        if self._context_panel_visible:
            context_panel.styles.display = "block"
            chat_area.styles.width = "70%"
        else:
            context_panel.styles.display = "none"
            chat_area.styles.width = "100%"

        self.notify(
            f"Context panel {'shown' if self._context_panel_visible else 'hidden'}"
        )

    def action_toggle_sql_section(self) -> None:
        """Toggle the SQL panel's collapsed state."""
        if self._context_panel:
            try:
                sql_panel = self._context_panel.sql_panel
                sql_panel.collapsed = not sql_panel.collapsed
            except Exception:
                logger.debug("toggle sql section failed", exc_info=True)

    def action_toggle_results_section(self) -> None:
        """Toggle the results panel's collapsed state."""
        if self._context_panel:
            try:
                results_panel = self._context_panel.results_panel
                results_panel.collapsed = not results_panel.collapsed
            except Exception:
                logger.debug("toggle results section failed", exc_info=True)

    def action_toggle_all_sections(self) -> None:
        """Toggle SQL and results panels together."""
        if not self._context_panel:
            return
        try:
            sql_panel = self._context_panel.sql_panel
            results_panel = self._context_panel.results_panel
        except Exception:
            logger.debug("toggle all failed", exc_info=True)
            return
        # Collapse all if any is expanded; otherwise expand all
        any_expanded = not sql_panel.collapsed or not results_panel.collapsed
        sql_panel.collapsed = any_expanded
        results_panel.collapsed = any_expanded

    def action_open_image(self) -> None:
        """Open the most recent image from the conversation."""
        if not self._last_image_url:
            self.display_message("system", "No image in this conversation yet.")
            return
        import webbrowser

        webbrowser.open(self._last_image_url)

    def action_save_screenshot(self, filename: str | None = None) -> None:
        """Save screenshot of the current screen.

        Args:
            filename: Optional filename for the screenshot.
            Defaults to timestamped filename.
        """
        from pathlib import Path

        if filename is None:
            timestamp = datetime.now().strftime("%Y-%m-%d at %H.%M.%S")
            filename = f"esdc-chat-{timestamp}.png"

        # Save to screenshot directory
        screenshot_dir = Path.cwd() / "screenshot"
        screenshot_dir.mkdir(exist_ok=True)

        filepath = screenshot_dir / filename

        # Note: Full terminal screenshot requires external tools like screenshot CLI
        # For now, notify user and suggest using system screenshot
        self.notify(f"Use terminal screenshot tool. Suggested path: {filepath}")
