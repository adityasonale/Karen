"""
The turn log: every exchange as it happened, in three tables (database/models.py):

    turns              ts, speaker, thread, route, query, response; processed and
                       episode_id are set later by the episode builder (episodic.py)
    turn_steps         each action step of the turn: agent, task, response, outcome
    step_tool_calls    every tool call of that step: name, args, result, status

Recording is the same for every agent and tool; nothing here knows a tool's
name. A call's status comes from its ToolMessage: status="error" when the tool
raised ToolException (core/tools.py), plus the approval gate's marker for
calls it refused or the user declined (orchestrator/agents/base.py). Calls
that waited for an earlier result ("deferred") never ran and aren't recorded.
"""
from dataclasses import dataclass
from datetime import datetime

from langchain_core.messages import AIMessage, ToolMessage

# Tool results can be long (an inbox, a web page); the log keeps the start.
_MAX_RESULT_CHARS = 2000


def _text(content) -> str:
    """ToolMessage content as plain text: MCP tools hand back a list of content blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(block.get("text", "") if isinstance(block, dict) else str(block) for block in content)
    return str(content)


def _gate(message: ToolMessage) -> str | None:
    return (message.artifact or {}).get("gate") if isinstance(message.artifact, dict) else None


def _status(message: ToolMessage) -> str:
    gate = _gate(message)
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
            if answer is None or _gate(answer) == "deferred":   # waited, never ran
                continue
            calls.append({
                "tool_name": call["name"],
                "args": call.get("args") or {},
                "result": _text(answer.content)[:_MAX_RESULT_CHARS],
                "status": _status(answer),
            })
    return calls


def outcome(tool_calls: list[dict]) -> str:
    """
    no_action if the step made no tool call (the agent only replied), failed if
    any call failed or was refused, cancelled if the user declined one, else success.
    """
    if not tool_calls:
        return "no_action"
    statuses = {call["status"] for call in tool_calls}
    if statuses & {"error", "refused"}:
        return "failed"
    if "declined" in statuses:
        return "cancelled"
    return "success"


def step(agent: str, task: str | None, messages: list, response: str | None) -> dict:
    """One finished action step as plain data (kept in graph state until the turn is written)."""
    tool_calls = tool_calls_from_messages(messages)
    return {"agent": agent, "task": task, "response": response,
            "outcome": outcome(tool_calls), "tool_calls": tool_calls}


@dataclass(frozen=True)
class RecalledStep:
    """An action step as the read path sees it (plain data, no database session)."""
    ts: datetime                   # its turn's time
    agent: str
    request: str | None            # the step's task
    response: str | None
    outcome: str
    tool_calls: tuple[dict, ...]   # {"tool_name", "status", "result"}, in call order


class TurnLog:
    """Reads and writes the turn log in data/karen.db."""

    def __init__(self, session_factory=None):
        if session_factory is None:
            from database.database import SessionLocal
            session_factory = SessionLocal
        self._session_factory = session_factory

    def add(self, *, route: str, query: str | None, response: str | None, steps: list[dict],
            speaker_id: str | None, thread_id: str | None, ts: datetime | None = None) -> None:
        from database.models import StepToolCall, Turn, TurnStep

        db = self._session_factory()
        try:
            db.add(Turn(
                ts=ts or datetime.now(),
                thread_id=thread_id,
                speaker_id=speaker_id,
                route=route,
                query=query,
                response=response,
                steps=[
                    TurnStep(agent=s["agent"], task=s["task"], response=s["response"], outcome=s["outcome"],
                             tool_calls=[StepToolCall(**call) for call in s["tool_calls"]])
                    for s in steps
                ],
            ))
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def recent_steps(self, k: int, unprocessed_only: bool = False) -> list[RecalledStep]:
        """
        The k most recent action steps, oldest first. unprocessed_only: only
        steps of turns the episode builder hasn't processed yet (the rest are
        in episodes).
        """
        from database.models import Turn, TurnStep

        db = self._session_factory()
        try:
            query = db.query(TurnStep, Turn.ts).join(Turn)
            if unprocessed_only:
                query = query.filter(Turn.processed.is_(False))
            rows = query.order_by(Turn.ts.desc(), TurnStep.id.desc()).limit(k).all()
            return [
                RecalledStep(
                    ts=ts, agent=s.agent, request=s.task, response=s.response, outcome=s.outcome,
                    tool_calls=tuple({"tool_name": c.tool_name, "status": c.status, "result": c.result}
                                     for c in s.tool_calls),
                )
                for s, ts in reversed(rows)
            ]
        finally:
            db.close()
