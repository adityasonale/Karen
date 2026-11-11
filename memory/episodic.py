"""
Episodic memory: what Karen did, one episode per action step, in two tables
(database/models.py):

    episodes             ts, speaker, thread, agent (route), request (the
                         resolved task), response, outcome
    episode_tool_calls   every tool call of that step: name, args, result, status

Recording is the same for every agent and tool; nothing here knows a tool's
name. A call's status comes from its ToolMessage: status="error" when the tool
raised ToolException (core/tools.py), plus the approval gate's marker for
calls it refused or the user declined (orchestrator/agents/base.py).
"""
from dataclasses import dataclass
from datetime import datetime

from langchain_core.messages import AIMessage, ToolMessage

# Tool results can be long (an inbox, a web page); the episode keeps the start.
_MAX_RESULT_CHARS = 2000


def _text(content) -> str:
    """ToolMessage content as plain text: MCP tools hand back a list of content blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(block.get("text", "") if isinstance(block, dict) else str(block) for block in content)
    return str(content)


def _status(message: ToolMessage) -> str:
    gate = (message.artifact or {}).get("gate") if isinstance(message.artifact, dict) else None
    if gate in ("refused", "declined"):
        return gate
    return "error" if message.status == "error" else "ok"


def tool_calls_from_messages(messages: list) -> list[dict]:
    """Every answered tool call in an agent's messages, in call order."""
    answers = {m.tool_call_id: m for m in messages if isinstance(m, ToolMessage)}
    calls = []
    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        for call in message.tool_calls:
            answer = answers.get(call["id"])
            if answer is None:
                continue
            calls.append({
                "tool_name": call["name"],
                "args": call.get("args") or {},
                "result": _text(answer.content)[:_MAX_RESULT_CHARS],
                "status": _status(answer),
            })
    return calls


def outcome(tool_calls: list[dict]) -> str:
    """failed if any call failed or was refused, cancelled if the user declined one, else success."""
    statuses = {call["status"] for call in tool_calls}
    if statuses & {"error", "refused"}:
        return "failed"
    if "declined" in statuses:
        return "cancelled"
    return "success"


@dataclass(frozen=True)
class RecalledEpisode:
    """An episode as the read path sees it (plain data, no database session)."""
    ts: datetime
    agent: str
    request: str | None
    response: str | None
    outcome: str
    tool_calls: tuple[dict, ...]   # {"tool_name", "status", "result"}, in call order


class EpisodicStore:
    """Writes episodes to data/karen.db."""

    def __init__(self, session_factory=None):
        if session_factory is None:
            from database.database import SessionLocal
            session_factory = SessionLocal
        self._session_factory = session_factory

    def add(self, *, agent: str, request: str | None, response: str | None, outcome: str,
            tool_calls: list[dict], speaker_id: str | None, thread_id: str | None,
            ts: datetime | None = None) -> None:
        from database.models import Episode, EpisodeToolCall

        db = self._session_factory()
        try:
            db.add(Episode(
                ts=ts or datetime.now(),
                thread_id=thread_id,
                speaker_id=speaker_id,
                agent=agent,
                request=request,
                response=response,
                outcome=outcome,
                tool_calls=[EpisodeToolCall(**call) for call in tool_calls],
            ))
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def recent(self, k: int) -> list[RecalledEpisode]:
        """The k most recent episodes, oldest first."""
        from database.models import Episode

        db = self._session_factory()
        try:
            rows = db.query(Episode).order_by(Episode.ts.desc(), Episode.id.desc()).limit(k).all()
            return [
                RecalledEpisode(
                    ts=row.ts, agent=row.agent, request=row.request, response=row.response, outcome=row.outcome,
                    tool_calls=tuple({"tool_name": c.tool_name, "status": c.status, "result": c.result}
                                     for c in row.tool_calls),
                )
                for row in reversed(rows)
            ]
        finally:
            db.close()
