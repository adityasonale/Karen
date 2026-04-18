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
            llm=self.container.llm,
            embed_model=self.container.embeddings,
            memory_engine=self.container.memory_engine,
            speaker=self.container.speaker,
            threshold=self.container.config['similarity_threshold']
        )
        return GraphBuilder(nodes).build_graph()
    
    def run(self, query: str, thread_id: str = "session-001"):
        return self.graph.invoke(
            {"query": query},
            config={"configurable": {"thread_id": thread_id}}
        )