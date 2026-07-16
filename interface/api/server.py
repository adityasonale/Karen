"""FastAPI interface"""
import asyncio
from fastapi import FastAPI, HTTPException, Security
from fastapi.security import APIKeyHeader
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
        self.assistant = container.assistant
        self.app = self._create_app()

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
            try:
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(
                    None,
                    lambda: self.assistant.run(request.query, thread_id=request.thread_id)
                )

                return ChatResponse(
                    response=result["response"],
                    thread_id=request.thread_id,
                    pending=result["pending"],
                    question=result["question"],
                )
            except Exception as e:
                logger.error("Error handling /chat request (thread_id=%s): %s", request.thread_id, e, exc_info=True)
                raise HTTPException(status_code=500, detail="Something went wrong processing your request.")

        @app.get("/health")
        async def health():
            return {"status": "healthy"}

        return app

    def run(self, host: str = "0.0.0.0", port: int = 8000):
        logger.info("Starting Karen API on %s:%s", host, port)
        uvicorn.run(self.app, host=host, port=port)
