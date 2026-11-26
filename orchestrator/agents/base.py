from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt

from core.tools import APPROVE, REFUSE
from utils import sanitize_untrusted, has_hidden_chars
from ..state import GraphState

_YES = ("yes", "y", "send", "ok", "sure", "confirm")

# Tool rounds one ReAct request may take before the model must answer without
# tools. Each round is agent → gate → tools (3 graph steps), so 5 rounds stay
# well inside the graph's recursion_limit of 25 (core/assistant.py) and a model
# that keeps retrying refused calls gets a reply instead of GraphRecursionError.
_MAX_TOOL_ROUNDS = 5
_TOOL_LIMIT_NOTE = (
    "You have reached the limit of tool calls for this request. Don't call any more tools. "
    "Answer now with what you found; if you couldn't get the answer, say so briefly and why."
)


class AgentBase:
    """
    Shared plumbing for a tool-calling agent (the single loop, orchestrator/loop.py):
    tool binding from the tool registry and the gate every tool call passes
    through. The subclass supplies the nodes and the graph.

    Subclasses set:
    - name: recorded with the turn's steps
    - can_ask: also bind the asks_user tools (ask_user), answered by ask_node
    - approval_prompt / declined_message / approval_fields /
      describe_call(): how the approval question reads
    """

    name: str = ""
    can_ask: bool = False
    approval_prompt: str = "Go ahead? (yes/no)"
    declined_message: str = "User declined this action. Do not run it. Ask what they'd like to change."
    # Argument names checked for hidden characters, in display order; None → every argument
    approval_fields: tuple[str, ...] | None = None

    def __init__(self, llm, tool_registry):
        self._base_llm = llm
        self.llm = llm
        self.tool_registry = tool_registry   # core.tools.ToolRegistry
        self.tools = None
        self.tool_node = ToolNode([])
        self._bind_tools()

    def _bind_tools(self):
        """Set self.tools, self.llm (bound) and self.tool_node. The subclass decides which tools."""
        raise NotImplementedError

    def should_continue(self, state: GraphState) -> str:
        last_message = state["messages"][-1]
        if isinstance(last_message, AIMessage) and last_message.tool_calls:
            # Any question in the reply, not only a first one: ask_node answers every call
            if any(self.tool_registry.asks_user(tc["name"]) for tc in last_message.tool_calls):
                return "ask"
            return "gate"
        return "end"

    def tools_node(self, state: GraphState) -> dict:
        """
        Runs this round's calls (split_calls), in batches: parallel_safe calls
        together, any other call alone. Calls that have to wait are answered
        with a "Not run" message instead.
        """
        run, deferred = split_calls(state["messages"][-1].tool_calls, self.tool_registry)
        messages = []
        for batch in _batches(run, self.tool_registry):
            # self.tool_node, not a stored ToolNode, so a late _bind_tools() is picked up
            batch_state = {**state, "messages": [AIMessage(content="", tool_calls=batch)]}
            messages += self.tool_node.invoke(batch_state)["messages"]
        return {"messages": messages + _deferred_messages(deferred, _result_of(run))}

    def gate_node(self, state: GraphState):
        """
        Every tool call passes here before it runs (core/tools.py: PERMISSIONS):
        - any call refused for this speaker → nothing runs; the model is told why
        - any call needing approval → interrupt() with the question; yes → run all
        - otherwise → run

        Approval is the strongest control against a prompt injection reaching an
        outward action: web content can flow into later steps of a turn, and no
        prompt-level defence is reliable.

        All of this applies to this round's calls only (split_calls). The calls
        that wait are never approved or refused here; they're answered "Not run"
        and the model calls them again with the earlier result in hand, so an
        approval always covers what actually runs.

        Everything before interrupt() must be side-effect-free — this node
        re-runs from the top on resume.
        """
        calls, deferred = split_calls(state["messages"][-1].tool_calls, self.tool_registry)
        waiting = _deferred_messages(deferred, _result_of(calls))
        relationship = (state.get("speaker") or {}).get("relationship")
        decisions = {tc["id"]: self.tool_registry.decide(tc["name"], relationship) for tc in calls}

        refused = [tc for tc in calls if decisions[tc["id"]] == REFUSE]
        if refused:
            names = ", ".join(sorted({tc["name"] for tc in refused}))
            return Command(goto="agent", update={"messages": [
                ToolMessage(
                    content=(f"Not allowed: {tc['name']} is not permitted for the person speaking. "
                             "Tell them you can't do that for them." if decisions[tc["id"]] == REFUSE else
                             f"Not run, because another action in this request ({names}) is not permitted."),
                    tool_call_id=tc["id"],
                    status="error",
                    artifact={"gate": "refused"},
                )
                for tc in calls
            ] + waiting})

        to_approve = [tc for tc in calls if decisions[tc["id"]] == APPROVE]
        if not to_approve:
            return Command(goto="tools")   # tools_node answers the waiting calls

        question = self.approval_question(to_approve, state)
        # Execution stops here. The checkpoint is saved; on resume with
        # Command(resume=answer) this node re-runs and interrupt() returns it.
        answer = interrupt({"question": question, "tool": to_approve[0]["name"], "args": to_approve[0]["args"]})
        if str(answer).strip().lower() in _YES:
            return Command(goto="tools")

        # Declined: every tool_call needs a ToolMessage reply or the next LLM
        # call fails — answer them all with the refusal, loop back to agent.
        return Command(goto="agent", update={"messages": [
            ToolMessage(content=self.declined_message, tool_call_id=tc["id"], status="error",
                        artifact={"gate": "declined"})
            for tc in calls
        ] + waiting})

    def approval_question(self, calls: list[dict], state: GraphState) -> str:
        lines: list[str] = []
        for call in calls:
            if lines:
                lines.append("")
            lines += self.describe_call(call)

        suspicious: list[str] = []
        for call in calls:
            fields = self.approval_fields or tuple(call["args"])
            for field in fields:
                if field not in suspicious and has_hidden_chars(str(call["args"].get(field) or "")):
                    suspicious.append(field)
        if self.approval_fields:
            suspicious.sort(key=self.approval_fields.index)
        if suspicious:
            lines += ["", f"  !!  HIDDEN CHARACTERS DETECTED in: {', '.join(suspicious)}"]

        if state.get("untrusted_context"):
            lines += [
                "",
                "  !!  Content derives from web research (untrusted source) —",
                "      check the recipient and body carefully before sending.",
            ]
        lines.append(self.approval_prompt)
        return "\n".join(lines)

    def describe_call(self, call: dict) -> list[str]:
        """How one call reads in the approval question. Arguments are shown sanitized."""
        lines = [f"You are about to run {call['name']}:"]
        for key, value in call["args"].items():
            lines.append(f"  {key}: {sanitize_untrusted(str(value)) if value not in (None, '') else '—'}")
        return lines

    def ask_node(self, state: GraphState):
        """
        Clarifying-question gate: pause on the reply's first question and deliver
        the user's answer as its tool result. Every other call in the reply
        (before or after it, a second question too) waits: the answer can change
        what the model should do, so it calls them again once it has it.
        """
        calls = state["messages"][-1].tool_calls
        question = next(tc for tc in calls if self.tool_registry.asks_user(tc["name"]))
        answer = interrupt({"question": question["args"]["question"]})
        others = [tc for tc in calls if tc["id"] != question["id"]]
        return Command(goto="agent", update={"messages": [
            ToolMessage(content=str(answer), tool_call_id=question["id"])
        ] + _deferred_messages(others, "the user's answer")})

    def _invoke_with_retry(self, messages):
        # Retries (connection errors, 429, 5xx — incl. llm-server's 503 when the
        # local model is busy) are handled by the client itself: see max_retries
        # in llm/client.py.
        if _tool_rounds(messages) >= _MAX_TOOL_ROUNDS:
            # No tools bound, so the reply can't open another round. The note
            # goes to this call only; it isn't added to the agent's messages.
            return self._base_llm.invoke(messages + [HumanMessage(content=_TOOL_LIMIT_NOTE)])
        return self.llm.invoke(messages)

    def _clean_response(self, response: AIMessage) -> str:
        return AIMessage(content=response.content, tool_calls=response.tool_calls)


def split_calls(calls: list[dict], registry) -> tuple[list[dict], list[dict]]:
    """
    (run, deferred): which calls of one reply run this round. Every call after
    the first one that isn't read_only waits, because the model chose it
    before seeing that call's result ("set a reminder and email that it's
    set"). So a call that changes something is always the last to run, and
    the model calls the rest again once it knows how that went.
    """
    for i, call in enumerate(calls):
        if not registry.read_only(call["name"]):
            return calls[:i + 1], calls[i + 1:]
    return list(calls), []


def _batches(calls: list[dict], registry) -> list[list[dict]]:
    """Consecutive parallel_safe calls run together; any other call runs alone. Order is kept."""
    batches: list[list[dict]] = []
    together = False
    for call in calls:
        safe = registry.parallel_safe(call["name"])
        if safe and together:
            batches[-1].append(call)
        else:
            batches.append([call])
        together = safe
    return batches


def _result_of(run: list[dict]) -> str:
    """What deferred calls wait for: the last call that runs, the one that changes something."""
    return f"the result of {run[-1]['name']}" if run else ""


def _deferred_messages(deferred: list[dict], waiting_for: str) -> list[ToolMessage]:
    """Answers for the calls that wait. memory/turns.py leaves them out: they never ran."""
    return [
        ToolMessage(
            content=f"Not run: it has to wait for {waiting_for}. Call it again if it still applies.",
            tool_call_id=tc["id"],
            name=tc["name"],
            status="error",
            artifact={"gate": "deferred"},
        )
        for tc in deferred
    ]


def _tool_rounds(messages) -> int:
    """Tool-calling replies since the last user message, i.e. rounds taken for the current request."""
    rounds = 0
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        if isinstance(message, AIMessage) and message.tool_calls:
            rounds += 1
    return rounds
