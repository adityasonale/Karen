import json

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from ..state import ResearchState
from tools.search_tools import search_tool, extract_json
from llm.prompts._shared import (
    karenResearchPlannerSystem,
    KarenResearchIterationSystem,
    KarenResearchSynthesize,
)


class ResearchAgent:

    def __init__(self, llm: BaseChatModel):
        self.llm = llm
        self.max_iterations = 3

    def supervisor_node(self, state: ResearchState) -> dict:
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

            first_query = plan[0] if plan else query
            print(f"[ResearchAgent] Plan: {plan}")
            return {
                "research_plan": plan,
                "search_query":  first_query,
                "decision":      "search",
            }

        # -------- SUBSEQUENT ITERATIONS: evaluate progress --------
        notes_text = json.dumps(notes, indent=2)
        plan_text  = "\n".join(f"- {q}" for q in research_plan)
        user_content = (
            f"User question: {query}\n\n"
            f"Research plan:\n{plan_text}\n\n"
            f"Research notes so far:\n{notes_text}"
        )
        response = self.llm.invoke([
            SystemMessage(content=KarenResearchIterationSystem),
            HumanMessage(content=user_content),
        ])
        try:
            parsed       = extract_json(response.content)
            decision     = parsed.get("decision", "synthesize")
            search_query = parsed.get("search_query", "")
        except ValueError:
            print("[ResearchAgent] Failed to parse iteration decision — defaulting to synthesize")
            decision     = "synthesize"
            search_query = ""

        print(f"[ResearchAgent] Iteration {iteration} decision: {decision!r}")
        return {
            "decision":     decision,
            "search_query": search_query,
        }

    def search_node(self, state: ResearchState) -> dict:
        """Runs the search tool and appends results to notes."""
        search_query  = state.get("search_query") or state["query"]
        iteration     = state.get("iteration", 0)
        current_notes = state.get("notes") or []

        print(f"[ResearchAgent] Searching: {search_query!r} (iteration {iteration + 1})")
        results = search_tool.invoke({"query": search_query})

        note = {
            "search_query": search_query,
            "results":      results,
        }
        return {
            "notes":     current_notes + [note],
            "iteration": iteration + 1,
        }

    def synthesize_node(self, state: ResearchState) -> dict:
        """Synthesizes all research notes into a final answer."""
        query      = state["query"]
        notes      = state.get("notes") or []
        notes_text = json.dumps(notes, indent=2)

        print(f"[ResearchAgent] Synthesizing answer from {len(notes)} note(s)")
        user_content = (
            f"User question: {query}\n\n"
            f"Research notes:\n{notes_text}"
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

    def route(self, state: ResearchState) -> str:
        """Routes to 'search' or 'synthesize' based on state['decision']."""
        return state.get("decision", "synthesize")
