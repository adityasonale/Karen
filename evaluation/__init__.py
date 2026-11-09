"""
Compatibility shim for ragas.

ragas (<=0.4.3) does `from langchain_community.chat_models.vertexai import ChatVertexAI`
at import time, but langchain-community 0.4.x removed that module. ragas only uses
the class in an isinstance() check for n-completion support, so a placeholder class
is enough. Karen's LLM is ChatOpenAI (via llm-server), so it is never matched.

Remove this once ragas drops the import.
"""

import sys
import types

try:
    import langchain_community.chat_models.vertexai  # noqa: F401
except ImportError:
    _shim = types.ModuleType("langchain_community.chat_models.vertexai")

    class ChatVertexAI:  # placeholder; never instantiated
        pass

    _shim.ChatVertexAI = ChatVertexAI
    sys.modules[_shim.__name__] = _shim
