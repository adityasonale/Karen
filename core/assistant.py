from langgraph_module.nodes import Nodes
from langgraph_module.builders import GraphBuilder

class VirtualAssistant:
    """core assistant engine"""

    def __init__(self, container):
        self.container = container
        self.graph = self._build_graph()

    def _build_graph(self):
        nodes = Nodes(
            vstore=self.container.vector_store,
            memory_engine=self.container.memory_engine,
            speaker=self.container.speaker,
            threshold=self.container.config['similarity_threshold'],
            thread_worker=self.container.thread_worker,
        )
        return GraphBuilder(nodes).build_graph(mode=self.container.mode)
    
    def run(self, query: str, thread_id: str = "session-001"):
        return self.graph.invoke(
            {"query": query},
            config={"configurable": {"thread_id": thread_id}}
        )