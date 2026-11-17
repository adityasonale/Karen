from .state import GraphState, ResearchAgentState
from langchain_core.messages import AIMessage

class ResearchAgentWrapper:
    def __init__(self, graph):
        self.graph = graph

    def __call__(self, state: GraphState) -> dict:
        result = self.graph.invoke({
            "query": state["query"],
            "iteration": 0,
            "max_iterations": 3,
            "answer": "",
        })

        final = result.get("answer", "I couldn't find an answer to that.")
        # The loop's research tool reads `response` and marks it untrusted.
        return {
            "response": final,
            "messages": [AIMessage(content=final)],
        }
