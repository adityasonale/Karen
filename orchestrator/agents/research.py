import json

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from langgraph.graph import StateGraph, END

from llm.client import create_chat_model
from ..state import ResearchAgentState
from .base import ActionAgent
from ..wrappers import ResearchAgentWrapper
from tools.search_tools import extract_json
from utils import wrap_untrusted
from llm.prompts._shared import (
    karenResearchPlannerSystem,
    KarenResearchIterationSystem,
    KarenResearchSynthesize,
)


class ResearchAgent(ActionAgent):
    name = "research"
    description = "user wants to research a topic, look up information, or get facts from the web"
    capability = "Research — look up information on the web"
    # Output is built from web results — later plan steps receive it marked as data.
    untrusted_output = True

    @classmethod
    def from_container(cls, container):
        return cls(llm=create_chat_model("research"), search=container.tools.spec("search_tool").tool)

    def build(self, checkpointer):
        """Plan-and-execute loop on its own state, bridged from GraphState by ResearchAgentWrapper."""
        builder = StateGraph(ResearchAgentState)
        builder.add_node("supervisor", self.supervisor_node)
        builder.add_node("search", self.search_node)
        builder.add_node("synthesize", self.synthesize_node)
        builder.set_entry_point("supervisor")
        builder.add_conditional_edges("supervisor", self.route, {"search": "search", "synthesize": "synthesize"})
        builder.add_edge("search", "supervisor")  # loop back for next iteration
        builder.add_edge("synthesize", END)
        return ResearchAgentWrapper(builder.compile(checkpointer=checkpointer))

    def __init__(self, llm: BaseChatModel, search):
        self.llm = llm
        self.search = search  # the web search tool (tools/catalog.py: untrusted output)
        self.max_iterations = 3

    def supervisor_node(self, state: ResearchAgentState) -> dict:
        """
        Three-branch state machine:
        1. Max iterations reached  → synthesize
        2. No plan yet (first run) → build plan, kick off first search
        3. Plan exists             → evaluate progress, search or synthesize
        """
        query          = state["query"]
        research_plan  = state.get("research_plan")
        notes          = state.get("notes") or []
        iteration      = state.get("iteration", 0)
        max_iterations = state.get("max_iterations", self.max_iterations)

        # -------- MAX ITERATIONS REACHED --------
        if iteration >= max_iterations:
            print(f"[ResearchAgent] Max iterations ({max_iterations}) reached → synthesize")
            return {"decision": "synthesize"}

        # -------- FIRST ITERATION: build research plan --------
        if not research_plan:
            print(f"[ResearchAgent] Building research plan for: {query!r}")
            response = self.llm.invoke([
                SystemMessage(content=karenResearchPlannerSystem),
                HumanMessage(content=query),
            ])
            try:
                parsed = extract_json(response.content)
                plan = parsed.get("plan", [query])
            except ValueError:
                print("[ResearchAgent] Failed to parse plan — falling back to raw query")
                plan = [query]

            print(f"[ResearchAgent] Plan: {plan}")
            return {
                "research_plan": plan,
                "plan_index": 1,
                "search_query": plan[0],
                "decision": "search",
            }

        # -------- SUBSEQUENT ITERATIONS: evaluate progress --------
        plan_index = state.get("plan_index", 1)
        notes_text = json.dumps(notes, indent=2)
        plan_text  = "\n".join(f"- {q}" for q in research_plan)

        # Notes hold raw web-search results — untrusted, attacker-influenceable text.
        user_content = (
            f"User question: {query}\n\n"
            f"Research plan:\n{plan_text}\n\n"
            f"Research notes so far:\n{wrap_untrusted(notes_text, 'research_notes')}"
        )
        response = self.llm.invoke([
            SystemMessage(content=KarenResearchIterationSystem),
            HumanMessage(content=user_content),
        ])
        try:
            parsed       = extract_json(response.content)
            decision     = parsed.get("decision", "synthesize")
        except ValueError:
            print("[ResearchAgent] Failed to parse iteration decision — defaulting to synthesize")
            decision     = "synthesize"

        # LLM wants to stop early
        if decision == "synthesize":
            print(f"[ResearchAgent] LLM satisfied with notes → synthesize early")
            return {"decision": "synthesize"}
        
        if plan_index < len(research_plan):
            next_query = research_plan[plan_index]
            print(f"[ResearchAgent] Plan step {plan_index + 1}/{len(research_plan)}: {next_query!r}")
            return {
                "search_query": next_query,
                "plan_index": plan_index + 1,
                "decision": "search"
            }
        
        # Plan exhausted
        print(f"[ResearchAgent] Plan exhausted → synthesize")
        return {"decision": "synthesize"}

    def search_node(self, state: ResearchAgentState) -> dict:
        """Runs the search tool and appends results to notes."""
        search_query  = state.get("search_query") or state["query"]
        iteration     = state.get("iteration", 0)
        current_notes = state.get("notes") or []

        print(f"[ResearchAgent] Searching: {search_query!r} (iteration {iteration + 1})")
        results = self.search.invoke({"query": search_query})

        note = {
            "search_query": search_query,
            "results":      results,
        }
        return {
            "notes":     current_notes + [note],
            "iteration": iteration + 1,
        }

    def synthesize_node(self, state: ResearchAgentState) -> dict:
        """Synthesizes all research notes into a final answer."""
        query      = state["query"]
        notes      = state.get("notes") or []
        notes_text = json.dumps(notes, indent=2)

        print(f"[ResearchAgent] Synthesizing answer from {len(notes)} note(s)")
        user_content = (
            f"User question: {query}\n\n"
            f"Research notes:\n{wrap_untrusted(notes_text, 'research_notes')}"
        )
        response = self.llm.invoke([
            SystemMessage(content=KarenResearchSynthesize),
            HumanMessage(content=user_content),
        ])
        try:
            parsed = extract_json(response.content)
            answer = parsed.get("answer", response.content)
        except ValueError:
            answer = response.content

        return {"answer": answer}

    def route(self, state: ResearchAgentState) -> str:
        """Routes to 'search' or 'synthesize' based on state['decision']."""
        return state.get("decision", "synthesize")
