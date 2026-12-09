import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_DIR = Path(os.environ.get("OCCUHEALTH_MODEL_DIR", Path(__file__).resolve().parents[1] / "models"))

FEATURES = [
    "age",
    "sex",
    "bmi_category",
    "smoking_status",
    "asthma_history",
    "copd",
    "hypertension",
    "diabetes",
]

app = FastAPI(
    title="OccuHealth AI",
    description="Research prototype: classifies self-reported NHIS absence. ",
    version="0.1.0",
)

# routers
from rag.router import router as rag_router
app.include_router(rag_router)

from rag.qa_router import router as qa_router
app.include_router(qa_router)

from agents.router import router as agent_router
app.include_router(agent_router)

from rag.admin_router import router as admin_router
app.include_router(admin_router)


class WorkerFeatures(BaseModel):
    age: int = Field(ge=18, le=85, description="85 represents age 85+")
    sex: Literal["Male", "Female"]
    bmi_category: Literal["Underweight", "Normal", "Overweight", "Obese"]
    smoking_status: Literal[
        "Current daily smoker",
        "Current occasional smoker",
        "Former smoker",
        "Never smoker",
    ]
    asthma_history: Literal[0, 1]
    copd: Literal[0, 1]
    hypertension: Literal[0, 1]
    diabetes: Literal[0, 1]


@lru_cache(maxsize=1)
def load_model():
    # Only load trusted artifacts produced by your model development notebook.
    try:
        model = joblib.load(MODEL_DIR / "absence_classifier.joblib")
        if set(model.feature_names_in_) != set(FEATURES):
            raise ValueError("The model does not match the eight-feature API schema")
        if 1 not in model.classes_:
            raise ValueError("Model does not contain positive class 1")
        return model
    except (OSError, ImportError, AttributeError, ValueError) as exc:
        raise HTTPException(503, detail="Model unavailable or incompatible.") from exc


def make_input(payload, model):
    return pd.DataFrame([payload.model_dump()])[list(model.feature_names_in_)]


def prediction(model, row):
    positive_index = list(model.classes_).index(1)
    probability = float(model.predict_proba(row)[0, positive_index])
    return {
        "target": "any_absence",
        "probability": probability,
        "interpretation": "Estimated probability of historical self-reported absence; ",
    }


@app.get("/health")
def health():
    model = load_model()
    return {
        "status": "ready",
        "classifier": type(model.named_steps["classifier"]).__name__,
    }


@app.post("/predict")
def predict(payload: WorkerFeatures):
    model = load_model()
    return prediction(model, make_input(payload, model))


@lru_cache(maxsize=1)
def load_explainer():
    model = load_model()
    try:
        import shap

        background = joblib.load(MODEL_DIR / "shap_background.joblib")
        names = list(model.named_steps["preprocessor"].get_feature_names_out())
        if (
            not isinstance(background, pd.DataFrame)
            or list(background.columns) != names
        ):
            raise ValueError("SHAP background does not match the fitted preprocessor")
        return shap.Explainer(model.named_steps["classifier"], background)
    except Exception as exc:
        raise HTTPException(503, detail="SHAP unavailable. Install compatible SHAP and save the transformed training background from the notebook.") from exc


@app.post("/explain")
def explain(payload: WorkerFeatures):
    model = load_model()
    row = make_input(payload, model)
    result = prediction(model, row)
    preprocessor = model.named_steps["preprocessor"]
    transformed = preprocessor.transform(row)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    names = list(preprocessor.get_feature_names_out())
    transformed = pd.DataFrame(transformed, columns=names)
    try:
        explanation = load_explainer()(transformed)
        values = np.asarray(explanation.values)
        base = np.asarray(explanation.base_values)
        # SHAP may expose one output or one output per class.
        if values.ndim == 3:
            pos = list(model.classes_).index(1)
            values = values[:, :, pos]
            base = base[:, pos]
        contributions = values[0]
        baseline = float(base.reshape(-1)[0])
        total = baseline + float(contributions.sum())
        prob = result["probability"]
        # Identify the units rather than interpreting raw SHAP values as probabilities.
        if np.isclose(1 / (1 + np.exp(-np.clip(total, -700, 700))), prob, atol=1e-4):
            units = "log_odds"
        elif np.isclose(total, prob, atol=1e-4):
            units = "probability"
        else:
            raise ValueError("SHAP sum does not match the positive-class model output")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(503, detail="Unable to explain this fitted model. Check classifier/SHAP compatibility and background.") from exc
    order = np.argsort(np.abs(contributions))[::-1]
    result["explanation"] = {
        "units": units,
        "baseline": baseline,
        "model_output": total,
        "top_features": [
            {"feature": names[i], "shap_value": float(contributions[i])}
            for i in order[:8]
        ],
        "other_features_sum": float(contributions[order[8:]].sum()),
        "note": "Feature contributions describe model associations, not causal effects.",
    }
    return result
