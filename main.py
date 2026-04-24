from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import joblib
from pathlib import Path
import os


Model_PATH = Path("model/sentiment_pipeline.pkl")

if not Model_PATH.exists():
    raise FileNotFoundError(f"Model file not found at {Model_PATH}. Please ensure the model is trained and saved correctly. Run saved_model.py to train and save the model before starting the API.")

pipeline = joblib.load(Model_PATH)

app = FastAPI(
    title="Sentiment Analysis API",
    description="API for predicting sentiment of product reviews using a trained machine learning model.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],           
    allow_credentials=True,
    allow_methods=["*"],           
    allow_headers=["*"],           
)


class ReviewRequest(BaseModel):
    review: str = Field(
        ...,             
        min_length=1,  
        example="This product is amazing! I loved it."
    )

class PredictionResponse(BaseModel):
    sentiment: str = Field(..., example="Positive")
    confidence: float = Field(..., example=0.95)
    message: str = Field(..., example="Prediction successful!")

@app.get("/", summary="API Information")
async def root():
    return {
        "name": "Sentiment Analysis API",
        "description": "API for predicting sentiment of product reviews using a trained machine learning model.",
        "version": "1.0.0",
    }

@app.get("/health", summary="Health Check")
async def health_check():
    return {
        "status": "OK",
        "model_loaded": pipeline is not None,
        "model_path": str(Model_PATH),
        "message": "API is up and running!"
    }

@app.post("/predict", response_model=PredictionResponse, summary="Predict Sentiment")
async def predict_sentiment(request: ReviewRequest):
    try:
        review_text = request.review
        prediction = pipeline.predict([review_text])[0]          
        confidence = max(pipeline.predict_proba([review_text])[0])
        return PredictionResponse(
            sentiment=prediction,                                 
            confidence=confidence,
            message="Prediction successful!"
        )
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))
    
