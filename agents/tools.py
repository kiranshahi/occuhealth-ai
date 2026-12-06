"""Read-only, allow-listed tools using the existing Python API handlers."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from rag.qa_router import rag_ask
from rag.router import SearchRequest

DemoProfile = Literal["demo_a", "demo_b"]
# These are invented examples, not NHIS respondents or real worker records.
DEMO_PROFILES = {
    "demo_a": dict(age=35, sex="Female", bmi_category="Normal",
                   smoking_status="Never smoker", asthma_history=0, copd=0,
                   hypertension=0, diabetes=0),
    "demo_b": dict(age=50, sex="Male", bmi_category="Overweight",
                   smoking_status="Former smoker", asthma_history=1, copd=0,
                   hypertension=1, diabetes=0),
}


class NoArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GuidanceArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=500,
                          description="A general occupational health guidance question without personal details")


def definition(name, description, schema):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": schema.model_json_schema(),
    }}


def available_tools(profile):
    tools = [definition("search_guidance",
        "Retrieve and generate source-cited general guidance about occupational health in Great Britain.",
        GuidanceArguments)]
    if profile in DEMO_PROFILES:
        tools += [
            definition("predict_absence", "Show the retrospective classifier output for the explicitly selected fictional demo profile. Not a future risk or employment decision.", NoArguments),
            definition("explain_prediction", "Show SHAP contributions AND the classifier output for the selected fictional demo profile. Use for prediction explanations; associations are not causal.", NoArguments),
        ]
    return tools


def execute_tool(name, arguments, profile):
    if name == "search_guidance":
        args = GuidanceArguments.model_validate(arguments)
        result = rag_ask(SearchRequest(question=args.question, k=3))
    elif name in ("predict_absence", "explain_prediction") and profile in DEMO_PROFILES:
        # Lazy import avoids a circular dependency when api.main mounts this router.
        from api.main import WorkerFeatures, predict, explain
        NoArguments.model_validate(arguments)
        payload = WorkerFeatures(**DEMO_PROFILES[profile])
        result = predict(payload) if name == "predict_absence" else explain(payload)
    else:
        raise ValueError("Tool not available for this request")
    return result
