
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from agents.tools import DemoProfile
from agents.runner import run_agent, AgentUnavailable

router = APIRouter(prefix="/agent", tags=["Agent"])

class AgentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=1000)
    demo_profile: DemoProfile | None = None


@router.post("/ask")
def agent_ask(request: AgentRequest):
    try:
        return run_agent(request.question, request.demo_profile)
    except AgentUnavailable as exc:
        raise HTTPException(503, detail="Local agent LLM unavailable.") from exc
