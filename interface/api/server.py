"""FastAPI interface"""
from core.assistant import VirtualAssistant
from langgraph_module.builders import build_graph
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
    def __init__(self, config: dict):
        self.config = config
        self.assistant = VirtualAssistant(config)
        
        # API builds graph with mode='chat' parameter
        self.graph = build_graph(prod=False, mode='chat')
        self.app = self._create_app()
    
    def _create_app(self) -> FastAPI:
        """Create FastAPI application"""
        app = FastAPI(title="Karen API", version="1.0.0")
        
        @app.post("/chat", response_model=ChatResponse)
        async def chat(request: ChatRequest):
            try:
                # API-specific invocation with custom parameters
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
        """Start API server"""
        print(f"Starting Karen API on {host}:{port}")
        uvicorn.run(self.app, host=host, port=port)