"""Explicit test-only API fixture. Never used by the default frontend/backend."""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
app = FastAPI(title="OccuHealth UI test fixture — mocked data only")


class Ask(BaseModel):
    question: str
    demo_profile: str | None = None


SOURCE = {"citation": 1, "id": "hse_stress_risk", "title": "Work-related stress risk assessment",
          "publisher": "HSE", "url": "https://www.hse.gov.uk/stress/risk-assessment.htm",
          "reviewed_on": "2026-12-06", "jurisdiction": "Great Britain"}
PRED = {"target": "any_absence", "probability": 0.42, "research_only": True,
        "explanation": {"units": "log_odds", "baseline": -0.32, "model_output": -0.3228,
                        "top_features": [{"feature": "numerical__age", "shap_value": -0.25},
                                         {"feature": "binary__hypertension", "shap_value": 0.17},
                                         {"feature": "categorical__bmi_category_Overweight", "shap_value": 0.0772}],
                        "other_features_sum": 0, "note": "Mock values; UI test only."}}
GUIDANCE = {"status": "answered", "answer": "Review workplace stress risk factors. [1]", "sources": [SOURCE]}


@app.post("/agent/ask")
def ask(payload: Ask):
    if "simulate error" in payload.question.lower():
        raise HTTPException(503, "Local agent LLM unavailable. Check Ollama.")
    if "car engine" in payload.question.lower():
        return {"status": "not_answered", "answer": "No supported tool answer was produced.",
                "sources": [], "tool_results": [], "stop_reason": "model_finished",
                "demo_profile": payload.demo_profile, "model": "qwen3:4b", "research_only": True}
    results = [{"tool": "search_guidance", "status": "ok", "result": GUIDANCE}]
    if payload.demo_profile:
        results.insert(0, {"tool": "explain_prediction", "status": "ok", "result": PRED})
    return {"status": "answered", "answer": GUIDANCE["answer"], "sources": [SOURCE],
            "tool_results": results, "stop_reason": "model_finished",
            "demo_profile": payload.demo_profile, "model": "qwen3:4b", "research_only": True}


@app.post("/explain")
def explain(payload: dict):
    return PRED
