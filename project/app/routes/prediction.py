
from fastapi import APIRouter, HTTPException

import pandas as pd

from app.schemas import (
    PredictionRequest,
    ClassificationResponse,
    RegressionResponse,
    CombinedPredictionResponse
)

from app.services.classifier import predict_classification
from app.services.regressor import predict_time


router = APIRouter()


def readings_to_dataframe(request: PredictionRequest):
    return pd.DataFrame([
        reading.to_dict()
        for reading in request.readings
    ])


@router.post(
    "/classify",
    response_model=ClassificationResponse
)
def classify(request: PredictionRequest):

    try:
        raw = readings_to_dataframe(request)

        result = predict_classification(raw)

        return result

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )


@router.post(
    "/predict-time",
    response_model=RegressionResponse
)
def predict_remaining_time(request: PredictionRequest):

    raw = readings_to_dataframe(request)

    result = predict_time(raw)

    return result


@router.post(
    "/predict",
    response_model=CombinedPredictionResponse
)
def predict_both(request: PredictionRequest):

    try:
        raw = readings_to_dataframe(request)

        classification_result = predict_classification(raw)

        regression_result = predict_time(raw)

        return {
            "classification": classification_result,
            "regression": regression_result
        }

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )
