from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import StateGraph, END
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


class ActionAgent:
    """
    The contract every action agent implements. An agent that fills this in
    and is listed in registry.ACTION_AGENTS is fully wired: the supervisor
    offers it, action_handler routes to it, and VirtualAssistant builds it.
    Nothing else needs editing to add one.

    - name / description: what the supervisor sees when planning. `name` is
      also the route value and the graph node name ("<name>_graph").
    - extra_routes: further {route_name: description} entries the supervisor
      may pick that should run this same agent.
    - untrusted_output: True if the agent's response carries external content
      (e.g. web results); later steps then receive it marked as data.
    - capability: optional user-facing phrase for what Karen can do through this
      agent, shown in the persona's "Known Systems" (see core/capabilities.py).
      Agents whose abilities come from MCP tools (email, music) leave it empty —
      those are listed from the live tools instead.
    - from_container(): gathers the agent's own dependencies.
    - build(checkpointer): returns the LangGraph node — a compiled subgraph or
      a plain callable.
    """

    name: str = ""
    description: str = ""
    extra_routes: dict[str, str] = {}
    untrusted_output: bool = False
    capability: str = ""

    @classmethod
    def from_container(cls, container) -> "ActionAgent":
        raise NotImplementedError

    def build(self, checkpointer):
        raise NotImplementedError

    @classmethod
    def routes(cls) -> dict[str, str]:
        """Every route name this agent answers to, with its supervisor description."""
        return {cls.name: cls.description, **cls.extra_routes}


class AgentBase(ActionAgent):
    """
    Shared plumbing for ReAct agents (reminder, system, music, email): tool
    binding from the tool registry, the ReAct graph, and the gate every tool
    call passes through. Each agent keeps its own agent_node (its prompt).

    Subclasses set:
    - tool_group: the registry group whose tools the agent binds
    - can_ask: also bind the asks_user tools (ask_user), answered by ask_node
    - approval_prompt / declined_message / approval_fields /
      describe_call(): how the approval question reads (EmailAgent overrides)
    """

    tool_group: str = ""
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
        """Bind the group's tools. MCP groups are empty while Veronica is down — retried on first use."""
        tools = self.tool_registry.group(self.tool_group)
        if tools:
            self.tools = tools
            asking = self.tool_registry.asking_tools() if self.can_ask else []
            # ask_user is bound to the LLM but never in the ToolNode: ask_node answers it
            self.llm = self._base_llm.bind_tools(tools + asking)
            self.tool_node = ToolNode(tools)
        return tools

    def build_react_graph(self, checkpointer):
        """
        agent → gate → tools → agent … → extract → END
                     ↘ ask (ask_user) → agent
        The gate decides per call, from the tool's risk and who is speaking:
        run, ask for approval first, or refuse. It routes with Command(goto=...).
        """
        builder = StateGraph(GraphState)
        builder.add_node("agent", self.agent_node)
        builder.add_node("gate", self.gate_node)
        builder.add_node("ask", self.ask_node)
        builder.add_node("tools", self.tools_node)
        builder.add_node("extract", self.extract_response)
        builder.set_entry_point("agent")
        builder.add_conditional_edges("agent", self.should_continue, {"ask": "ask", "gate": "gate", "end": "extract"})
        # tools loops back to agent so the LLM can react to the tool result
        builder.add_edge("tools", "agent")
        builder.add_edge("extract", END)
        return builder.compile(checkpointer=checkpointer)

    def should_continue(self, state: GraphState) -> str:
        last_message = state["messages"][-1]
        if isinstance(last_message, AIMessage) and last_message.tool_calls:
            if self.tool_registry.asks_user(last_message.tool_calls[0]["name"]):
                return "ask"
            return "gate"
        return "end"

    def tools_node(self, state: GraphState) -> dict:
        # A method, not the ToolNode itself, so a late _bind_tools() is picked up
        return self.tool_node.invoke(state)

    def gate_node(self, state: GraphState):
        """
        Every tool call passes here before it runs (core/tools.py: PERMISSIONS):
        - any call refused for this speaker → nothing runs; the model is told why
        - any call needing approval → interrupt() with the question; yes → run all
        - otherwise → run

        Approval is the strongest control against a prompt injection reaching an
        outward action: web content can flow into an agent through multi-step
        plans, and no prompt-level defence is reliable.

        Everything before interrupt() must be side-effect-free — this node
        re-runs from the top on resume.
        """
        last = state["messages"][-1]
        calls = last.tool_calls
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
            ]})

        to_approve = [tc for tc in calls if decisions[tc["id"]] == APPROVE]
        if not to_approve:
            return Command(goto="tools")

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
        ]})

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
        """Clarifying-question gate: pause, deliver the user's answer as the tool result."""
        tool_call = state["messages"][-1].tool_calls[0]
        answer = interrupt({"question": tool_call["args"]["question"]})
        return Command(goto="agent", update={"messages": [
            ToolMessage(content=str(answer), tool_call_id=tool_call["id"])
        ]})

    def extract_response(self, state: GraphState) -> dict:
        last_message = state["messages"][-1]
        return {"response": last_message.content}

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


def _tool_rounds(messages) -> int:
    """Tool-calling replies since the last user message, i.e. rounds taken for the current request."""
    rounds = 0
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        if isinstance(message, AIMessage) and message.tool_calls:
            rounds += 1
    return rounds
