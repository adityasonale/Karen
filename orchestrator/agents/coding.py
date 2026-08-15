from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.prebuilt import ToolNode
from ..state import GraphState
from .base import AgentBase
from tools.system_tools import FileSystemTools, CodingTools
from llm.prompts._shared import KarenCodingAgentSystem
from sandbox.manager import SandboxManager

from settings import WORKSPACE_PATH

class CodingAgent(AgentBase):
    def __init__(self, llm: BaseChatModel):
        self.file_system = FileSystemTools(workspace=WORKSPACE_PATH)
        self.sandbox = SandboxManager(name="karen-project", workspace=WORKSPACE_PATH)
        if not self.sandbox.exists():
            self.sandbox.create()
        self.coding = CodingTools(self.sandbox, workspace=WORKSPACE_PATH)
        self.tools = [
            self.file_system.list_files, 
            self.file_system.read_file, 
            # self.file_system.write_file,
            self.file_system.search_files, 
            self.coding.run_tests,
            self.coding.apply_patch
        ]
        self.llm = llm.bind_tools(tools=self.tools)
        self.tool_node = ToolNode(self.tools, handle_tool_errors=True)

    def agent_node(self, state: GraphState):
        messages = state.get("messages", [])

        if not messages:
            seed = [
                SystemMessage(content=KarenCodingAgentSystem),
                HumanMessage(content=state["query"]),
            ]
            response = self._invoke_with_retry(seed)
            return {"messages": seed + [self._clean_response(response)]}
        
        # Re-invoke with existing message history (includes tool results)
        response = self._invoke_with_retry(messages)
        cleaned = self._clean_response(response)

        if not cleaned.tool_calls:
            return {
            "messages": [cleaned],
            "response": cleaned.content,
        }
        return {"messages": [cleaned]}
