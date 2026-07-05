from fastapi import FastAPI
from pydantic import BaseModel
from llm.llm_service import create_llm_service

app = FastAPI()
llm = create_llm_service()


class LLMRequest(BaseModel):
    request_type: str
    request_name: str
    query: str
    memory: str = ""
    content: str = ""
    agents: str = ""


@app.post("/llm")
def run_llm(request: LLMRequest):
    response = llm.handle_request(request.model_dump())
    return {"response": response}
