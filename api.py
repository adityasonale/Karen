from fastapi import FastAPI
from pydantic import BaseModel

# request schema
class QueryRequest(BaseModel):
    query: str
    session_id: str = "1"   # default if not provided

def create_karen_app(graph):
    app = FastAPI( title="Karen API")

    @app.get("/")
    def root():
        return {"message": "Karen API is alive 🚀"}
    
    @app.post("/query")
    def query_karen(request: QueryRequest):
        try:
            response = graph.invoke(
                {"query": request.query},
                config={"thread_id": f"session-{request.session_id}"}
            )
            return {"response": response["response"]}
        except Exception as e:
            return {"error": str(e)}
    
    return app