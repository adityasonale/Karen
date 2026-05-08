from fastapi import FastAPI
from pydantic import BaseModel
from .llm_service import LLMServices

app = FastAPI()
llm = LLMServices()

class LLMRequest(BaseModel):
    request_type: str
    request_name: str
    query: str
    memory: str = ""
    content: str = ""

@app.post("/llm")
def run_llm(request: LLMRequest):
    response = llm.get_llm_response(request.model_dump())
    return {"response": response}