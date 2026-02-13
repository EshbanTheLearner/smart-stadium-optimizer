"""
FastAPI REST API for Stadium Operations Models
Production-ready endpoints for model predictions
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional
import joblib
import numpy as np
from pathlib import Path
import uvicorn

# Initialize FastAPI
app = FastAPI(
    title="Smart Stadium Operations API",
    description="ML-powered API for stadium operations optimization",
    version="1.0.0"
)

# Load models
MODEL_DIR = Path('models')
MODELS = {}

def load_models():
    """Load all trained models"""
    global MODELS
    
    try:
        MODELS['attendance'] = joblib.load(MODEL_DIR / 'attendance_model.joblib')
        MODELS['incidents'] = joblib.load(MODEL_DIR / 'incident_model.joblib')
        MODELS['resources'] = joblib.load(MODEL_DIR / 'resource_model.joblib')
        print("✅ Models loaded successfully")
    except Exception as e:
        print(f"❌ Error loading models: {e}")

# Load models on startup
@app.on_event("startup")
async def startup_event():
    load_models()


# Request/Response Models
class AttendancePredictionRequest(BaseModel):
    """Request for attendance prediction"""
    stadium_capacity: int = Field(..., ge=30000, le=100000)
    stage_numeric: int = Field(..., ge=1, le=5)
    match_importance: int = Field(..., ge=1, le=5)
    home_team_strength: float = Field(..., ge=0)
    away_team_strength: float = Field(..., ge=0)
    temperature: float = Field(..., ge=-10, le=50)
    humidity: float = Field(..., ge=0, le=100)
    weather_comfort: Optional[float] = Field(0.5, ge=0, le=1)
    years_since_first_wc: Optional[int] = Field(0, ge=0)
    is_modern_era: Optional[int] = Field(1, ge=0, le=1)
    
    class Config:
        schema_extra = {
            "example": {
                "stadium_capacity": 60000,
                "stage_numeric": 4,
                "match_importance": 4,
                "home_team_strength": 75.0,
                "away_team_strength": 80.0,
                "temperature": 25.0,
                "humidity": 60.0,
                "weather_comfort": 0.7,
                "years_since_first_wc": 90,
                "is_modern_era": 1
            }
        }


class IncidentPredictionRequest(BaseModel):
    """Request for incident prediction"""
    attendance_rate: float = Field(..., ge=0, le=1)
    stage_numeric: int = Field(..., ge=1, le=5)
    match_importance: int = Field(..., ge=1, le=5)
    staff_per_1000_attendees: float = Field(..., ge=0)
    concessions_per_1000_attendees: Optional[float] = Field(5.0, ge=0)
    temperature: float = Field(..., ge=-10, le=50)
    humidity: float = Field(..., ge=0, le=100)
    weather_comfort: float = Field(..., ge=0, le=1)
    team_strength_diff: Optional[float] = Field(0.0)
    parking_utilization: Optional[float] = Field(0.8, ge=0, le=1)
    
    class Config:
        schema_extra = {
            "example": {
                "attendance_rate": 0.85,
                "stage_numeric": 4,
                "match_importance": 4,
                "staff_per_1000_attendees": 10.0,
                "concessions_per_1000_attendees": 5.5,
                "temperature": 28.0,
                "humidity": 70.0,
                "weather_comfort": 0.6,
                "team_strength_diff": 5.0,
                "parking_utilization": 0.9
            }
        }


class ResourceOptimizationRequest(BaseModel):
    """Request for resource optimization"""
    attendance: int = Field(..., ge=10000, le=100000)
    stage_numeric: int = Field(..., ge=1, le=5)
    match_importance: int = Field(..., ge=1, le=5)
    total_incidents_rolling_mean: Optional[float] = Field(3.0, ge=0)
    weather_comfort: Optional[float] = Field(0.7, ge=0, le=1)
    parking_utilization: Optional[float] = Field(0.8, ge=0, le=1)
    
    class Config:
        schema_extra = {
            "example": {
                "attendance": 55000,
                "stage_numeric": 4,
                "match_importance": 4,
                "total_incidents_rolling_mean": 3.5,
                "weather_comfort": 0.7,
                "parking_utilization": 0.85
            }
        }


class PredictionResponse(BaseModel):
    """Generic prediction response"""
    prediction: float
    confidence: Optional[float] = None
    model_version: str = "1.0.0"
    metadata: Optional[dict] = None


# Health Check
@app.get("/")
def root():
    """Root endpoint"""
    return {
        "message": "Smart Stadium Operations API",
        "version": "1.0.0",
        "endpoints": {
            "/health": "Health check",
            "/predict/attendance": "Attendance forecasting",
            "/predict/incidents": "Incident risk prediction",
            "/predict/resources": "Resource optimization",
            "/docs": "API documentation"
        }
    }


@app.get("/health")
def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "models_loaded": len(MODELS),
        "models": list(MODELS.keys())
    }


# Prediction Endpoints
@app.post("/predict/attendance", response_model=PredictionResponse)
def predict_attendance(request: AttendancePredictionRequest):
    """
    Predict expected attendance for a match
    
    Returns predicted attendance count based on venue, match, and weather factors.
    """
    
    if 'attendance' not in MODELS:
        raise HTTPException(status_code=503, detail="Attendance model not loaded")
    
    try:
        # Prepare features
        features = np.array([[
            request.stadium_capacity,
            request.stage_numeric,
            request.match_importance,
            request.home_team_strength,
            request.away_team_strength,
            request.home_team_strength - request.away_team_strength,
            request.temperature,
            request.humidity,
            request.weather_comfort,
            request.years_since_first_wc,
            request.is_modern_era
        ]])
        
        # Predict
        prediction = MODELS['attendance'].predict(features)[0]
        
        # Calculate confidence (simplified)
        confidence = min(0.85, max(0.60, 1 - abs(prediction - request.stadium_capacity * 0.8) / request.stadium_capacity))
        
        return PredictionResponse(
            prediction=float(prediction),
            confidence=float(confidence),
            metadata={
                "stadium_capacity": request.stadium_capacity,
                "expected_utilization": prediction / request.stadium_capacity
            }
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.post("/predict/incidents", response_model=PredictionResponse)
def predict_incidents(request: IncidentPredictionRequest):
    """
    Predict incident risk level for a match
    
    Returns probability of high-incident event (security, medical, technical).
    """
    
    if 'incidents' not in MODELS:
        raise HTTPException(status_code=503, detail="Incident model not loaded")
    
    try:
        # Prepare features
        features = np.array([[
            request.attendance_rate,
            request.stage_numeric,
            request.match_importance,
            request.staff_per_1000_attendees,
            request.concessions_per_1000_attendees,
            request.temperature,
            request.humidity,
            request.weather_comfort,
            request.team_strength_diff,
            request.parking_utilization
        ]])
        
        # Predict probability
        prediction_proba = MODELS['incidents'].predict_proba(features)[0][1]
        
        # Risk level
        if prediction_proba > 0.7:
            risk_level = "HIGH"
        elif prediction_proba > 0.4:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"
        
        return PredictionResponse(
            prediction=float(prediction_proba),
            confidence=float(prediction_proba),
            metadata={
                "risk_level": risk_level,
                "recommendation": "Deploy additional security" if risk_level == "HIGH" else "Standard protocol"
            }
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.post("/predict/resources", response_model=dict)
def predict_resources(request: ResourceOptimizationRequest):
    """
    Optimize resource allocation for a match
    
    Returns recommended staffing levels (security, medical, operations).
    """
    
    if 'resources' not in MODELS:
        raise HTTPException(status_code=503, detail="Resource model not loaded")
    
    try:
        # Prepare features
        features = np.array([[
            request.attendance,
            request.stage_numeric,
            request.match_importance,
            request.total_incidents_rolling_mean,
            request.weather_comfort,
            request.parking_utilization
        ]])
        
        # Predict total staff
        total_staff = int(MODELS['resources'].predict(features)[0])
        
        # Allocate by function (rule-based for demo)
        security_staff = int(total_staff * 0.65)
        medical_staff = int(total_staff * 0.15)
        operations_staff = int(total_staff * 0.20)
        
        return {
            "total_staff": total_staff,
            "security_staff": security_staff,
            "medical_staff": medical_staff,
            "operations_staff": operations_staff,
            "concession_points": int(request.attendance / 800),
            "parking_spots_required": int(request.attendance * 0.6),
            "estimated_cost_usd": total_staff * 150,  # $150 per staff member
            "model_version": "1.0.0"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


# Batch Prediction
@app.post("/predict/batch")
def batch_predict(requests: List[dict]):
    """
    Batch prediction endpoint
    
    Process multiple predictions in one request for efficiency.
    """
    
    results = []
    
    for req in requests:
        prediction_type = req.get('type')
        
        try:
            if prediction_type == 'attendance':
                result = predict_attendance(AttendancePredictionRequest(**req['data']))
            elif prediction_type == 'incidents':
                result = predict_incidents(IncidentPredictionRequest(**req['data']))
            elif prediction_type == 'resources':
                result = predict_resources(ResourceOptimizationRequest(**req['data']))
            else:
                result = {"error": f"Unknown prediction type: {prediction_type}"}
            
            results.append(result)
            
        except Exception as e:
            results.append({"error": str(e)})
    
    return {"results": results}


if __name__ == "__main__":
    print("🚀 Starting Smart Stadium Operations API...")
    print("📚 API docs available at: http://localhost:8000/docs")
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        reload=True
    )
