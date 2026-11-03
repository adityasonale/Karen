from langchain_core.messages import AIMessage
from langgraph.graph import StateGraph, END

from ..state import GraphState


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
    Shared plumbing for ReAct-style agents (ReminderAgent, MusicAgent, EmailAgent):
    the should_continue/extract_response/retry logic is identical across them —
    only agent_node's prompt-seeding differs per agent, so that stays put.
    """

    def build_react_graph(self, checkpointer, tools_node=None):
        """
        The standard ReAct subgraph: agent → tools → agent … → extract → END.
        `tools_node` defaults to self.tool_node.
        """
        builder = StateGraph(GraphState)
        builder.add_node("agent", self.agent_node)
        builder.add_node("tools", tools_node or self.tool_node)
        builder.add_node("extract", self.extract_response)
        builder.set_entry_point("agent")
        builder.add_conditional_edges("agent", self.should_continue, {"tools": "tools", "end": "extract"})
        # tools loops back to agent so the LLM can react to the tool result
        builder.add_edge("tools", "agent")
        builder.add_edge("extract", END)
        return builder.compile(checkpointer=checkpointer)

    def should_continue(self, state: GraphState) -> str:
        last_message = state["messages"][-1]
        if isinstance(last_message, AIMessage) and last_message.tool_calls:
            return "tools"
        return "end"

    def extract_response(self, state: GraphState) -> dict:
        last_message = state["messages"][-1]
        return {"response": last_message.content}

    def _invoke_with_retry(self, messages):
        # Retries (connection errors, 429, 5xx — incl. llm-server's 503 when the
        # local model is busy) are handled by the client itself: see max_retries
        # in llm/client.py.
        return self.llm.invoke(messages)

    def _clean_response(self, response: AIMessage) -> str:
        return AIMessage(content=response.content, tool_calls=response.tool_calls)
