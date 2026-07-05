"""FastAPI interface"""
import asyncio
from fastapi import FastAPI, HTTPException, Security
from fastapi.security import APIKeyHeader
from langgraph.types import Command
from pydantic import BaseModel
import uvicorn

from settings import KAREN_API_ACCESS_KEY
from utils.logger import get_logger

logger = get_logger(__name__)

api_key_header = APIKeyHeader(name="X-API-Key")

class ChatRequest(BaseModel):
    query: str
    thread_id: str = "default"

class ChatResponse(BaseModel):
    response: str
    thread_id: str
    pending: bool = False
    question: str | None = None


class APIInterface:
    def __init__(self, container):
        self.graph = container.assistant.graph
        self.app = self._create_app()

        # thread_ids currently paused on an interrupt, waiting for the next
        # request on that thread_id to be treated as the answer
        self.pending_interrupts: set[str] = set()

    def verify_api_key(self, api_key: str = Security(api_key_header)):
        if not KAREN_API_ACCESS_KEY:
            raise HTTPException(status_code=500, detail="Server misconfigured: API key not set.")
        if api_key != KAREN_API_ACCESS_KEY:
            raise HTTPException(status_code=403, detail="Invalid Key for Server access.")

    def _create_app(self) -> FastAPI:
        app = FastAPI(title="Karen API", version="1.0.0")

        @app.post("/chat", response_model=ChatResponse)
        async def chat(request: ChatRequest, api_key: str = Security(api_key_header)):
            self.verify_api_key(api_key)
            config = {"configurable": {"thread_id": request.thread_id, "recursion_limit": 10}}
            try:
                if request.thread_id in self.pending_interrupts:
                    invoke_input = Command(resume=request.query)
                    self.pending_interrupts.discard(request.thread_id)
                else:
                    invoke_input = {"query": request.query}

                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(
                    None,
                    lambda: self.graph.invoke(invoke_input, config=config)
                )

                if result.get("__interrupt__"):
                    question = result["__interrupt__"][0].value.get("question", "Approve this action? (yes/no)")
                    self.pending_interrupts.add(request.thread_id)
                    return ChatResponse(thread_id=request.thread_id, pending=True, question=question)

                return ChatResponse(
                    response=result.get("response", ""),
                    thread_id=request.thread_id,
                )
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))

        @app.get("/health")
        async def health():
            return {"status": "healthy"}

        return app

    def run(self, host: str = "0.0.0.0", port: int = 8000):
        logger.info("Starting Karen API on %s:%s", host, port)
        uvicorn.run(self.app, host=host, port=port)