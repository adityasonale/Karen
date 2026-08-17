from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.tools import StructuredTool
from langgraph.prebuilt import ToolNode
from ..state import GraphState
from .base import AgentBase
from tools.system_tools import FileSystemTools
from tools.coding_tools import CodingTools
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
            StructuredTool.from_function(
                func=self.file_system.read_file,
                name="read_file",
                description="Read a text file from the workspace given its relative path.",
            ),
            StructuredTool.from_function(
                func=self.file_system.search_files,
                name="search_files",
                description="Search for a pattern across files in the workspace.",
            ),
            StructuredTool.from_function(
                func=self.coding.write_plan,
                name="write_plan",
                description="Write the agent's plan to plan.md before making any changes.",
            ),
            StructuredTool.from_function(
                func=self.coding.delete_plan,
                name="delete_plan",
                description="Delete plan.md after all changes are successfully applied.",
            ),
            StructuredTool.from_function(
                func=self.coding.crawl_workspace,
                name="crawl_workspace",
                description="Crawl the workspace and regenerate AGENT.md with the current file tree.",
            ),
            StructuredTool.from_function(
                func=self.coding.run_tests,
                name="run_tests",
                description="Run the project's tests and return the results.",
            ),
            StructuredTool.from_function(
                func=self.coding.apply_patch,
                name="apply_patch",
                description="Modify an existing file using search/replace patches.",
            ),
        ]
        self.llm = llm.bind_tools(tools=self.tools)
        self.tool_node = ToolNode(self.tools, handle_tool_errors=True)

    def agent_node(self, state: GraphState):
        messages = state.get("messages", [])

        if not messages:
            self.coding.crawl_workspace(WORKSPACE_PATH)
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
