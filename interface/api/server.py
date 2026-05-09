"""FastAPI interface"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

class ChatRequest(BaseModel):
    query: str
    thread_id: str = "default"

class ChatResponse(BaseModel):
    response: str
    thread_id: str


class APIInterface:
    def __init__(self, container):
        self.graph = container.assistant.graph
        self.app = self._create_app()

    def _create_app(self) -> FastAPI:
        app = FastAPI(title="Karen API", version="1.0.0")

        @app.post("/chat", response_model=ChatResponse)
        async def chat(request: ChatRequest):
            try:
                result = self.graph.invoke(
                    config={"thread_id": request.thread_id},
                    input={"query": request.query}
                )
                return ChatResponse(
                    response=result.get("response", ""),
                    thread_id=request.thread_id
                )
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))

        @app.get("/health")
        async def health():
            return {"status": "healthy"}

        return app

    def run(self, host: str = "0.0.0.0", port: int = 8000):
        print(f"Starting Karen API on {host}:{port}")
        uvicorn.run(self.app, host=host, port=port)