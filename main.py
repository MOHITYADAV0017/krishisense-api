from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib, numpy as np

app = FastAPI(title="KrishiSense Crop API")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

model = joblib.load("model.pkl")

class Inputs(BaseModel):
    N: float
    P: float
    K: float
    temperature: float
    humidity: float
    ph: float
    rainfall: float

@app.get("/")
def health():
    return {"status": "ok"}

@app.post("/api/recommend-crop")
def recommend(x: Inputs):
    row = [[x.N, x.P, x.K, x.temperature, x.humidity, x.ph, x.rainfall]]
    probs = model.predict_proba(row)[0]
    top = np.argsort(probs)[::-1][:5]
    return {"recommendations": [
        {"crop": str(model.classes_[i]), "match": round(float(probs[i]) * 100, 1)}
        for i in top
    ]}