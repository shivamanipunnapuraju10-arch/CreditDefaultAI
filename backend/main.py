from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session
from sqlalchemy import func
from pathlib import Path
import joblib
import numpy as np

from .schemas import PredictionInput
from .database import get_db, engine, Base
from .models import Customer, PredictionResult

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "saved_model"
FRONTEND_DIR = BASE_DIR / "frontend"

app = FastAPI(
    title="Credit Default Risk Prediction API",
    description="Cost-Sensitive Credit Default Prediction System",
    version="2.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Automatically create MySQL tables when the application starts
@app.on_event("startup")
def create_database_tables():
    Base.metadata.create_all(bind=engine)
    print("Database tables checked/created successfully.")


# Load reduced 10-feature model
model = joblib.load(MODEL_DIR / "random_forest_reduced.pkl")
model_info = joblib.load(MODEL_DIR / "model_info_reduced.pkl")

threshold = model_info["threshold"]
features = model_info["features"]


@app.get("/")
def home():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/health")
def health():
    return {
        "message": "Credit Default Risk Prediction API is running!",
        "model": model_info["model_name"],
        "features": len(features),
        "threshold": threshold
    }


@app.post("/predict")
def predict(input_data: PredictionInput, db: Session = Depends(get_db)):
    try:
        input_values = input_data.model_dump()
        values = [float(input_values[feature]) for feature in features]
        input_array = np.array(values).reshape(1, -1)

        if not np.isfinite(input_array).all():
            raise HTTPException(
                status_code=422,
                detail="Input values must be finite numbers."
            )

        probability = model.predict_proba(input_array)[0][1]
        prediction = int(probability >= threshold)

        result = (
            "Potential Default"
            if prediction == 1
            else "No Default"
        )

        customer_name = input_data.customer_name.strip() or "Guest"

        email = (
            input_data.email.strip()
            if input_data.email and input_data.email.strip()
            else None
        )

        customer = None

        if email:
            customer = (
                db.query(Customer)
                .filter(Customer.email == email)
                .first()
            )

        if customer is None:
            customer = Customer(
                customer_name=customer_name,
                email=email
            )
            db.add(customer)
            db.flush()
        else:
            customer.customer_name = customer_name

        prediction_record = PredictionResult(
            customer_id=customer.customer_id,
            default_probability=round(probability * 100, 2),
            prediction=prediction,
            result=result,
            threshold=threshold,
            model_name=model_info["model_name"]
        )

        db.add(prediction_record)
        db.commit()
        db.refresh(prediction_record)

        return {
            "customer_id": customer.customer_id,
            "prediction_id": prediction_record.prediction_id,
            "default_probability": round(probability * 100, 2),
            "prediction": prediction,
            "result": result,
            "threshold": threshold,
            "model": model_info["model_name"],
            "database_status": "Prediction saved successfully"
        }

    except HTTPException:
        db.rollback()
        raise

    except Exception as error:
        db.rollback()
        print("Prediction error:", error)

        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Please check input and database connection."
        )


# Prediction History API
@app.get("/prediction-history")
def prediction_history(db: Session = Depends(get_db)):
    try:
        records = (
            db.query(PredictionResult, Customer)
            .join(Customer)
            .order_by(PredictionResult.prediction_id.desc())
            .limit(100)
            .all()
        )

        return [
            {
                "prediction_id": prediction.prediction_id,
                "customer_name": customer.customer_name,
                "email": customer.email,
                "default_probability": float(
                    prediction.default_probability
                ),
                "result": prediction.result,
                "model": prediction.model_name,
                "predicted_at": prediction.predicted_at
            }
            for prediction, customer in records
        ]

    except Exception as error:
        print("History error:", error)
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve prediction history."
        )


# Dashboard Analytics API
@app.get("/dashboard-stats")
def dashboard_stats(db: Session = Depends(get_db)):
    try:
        total = db.query(func.count(
            PredictionResult.prediction_id
        )).scalar() or 0

        potential_defaults = db.query(func.count(
            PredictionResult.prediction_id
        )).filter(
            PredictionResult.prediction == 1
        ).scalar() or 0

        no_defaults = db.query(func.count(
            PredictionResult.prediction_id
        )).filter(
            PredictionResult.prediction == 0
        ).scalar() or 0

        average_probability = db.query(
            func.avg(PredictionResult.default_probability)
        ).scalar()

        return {
            "total_predictions": total,
            "potential_defaults": potential_defaults,
            "no_defaults": no_defaults,
            "average_probability": round(
                float(average_probability or 0), 2
            )
        }

    except Exception as error:
        print("Dashboard error:", error)
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve dashboard statistics."
        )


app.mount(
    "/",
    StaticFiles(directory=FRONTEND_DIR),
    name="frontend"
)