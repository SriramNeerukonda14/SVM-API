from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI()

# Load model and scaler
model = joblib.load("svm_model.pkl")
scaler = joblib.load("scaler.pkl")


class InputData(BaseModel):
    age: int
    sex: int
    bmi: float
    children: int
    smoker: int
    region: int


@app.get("/")
def home():
    return {"message":"SVM API Running Successfully"}


@app.post("/predict")
def predict(data: InputData):

    values = pd.DataFrame([[
        data.age,
        data.sex,
        data.bmi,
        data.children,
        data.smoker,
        data.region
    ]],
    columns=[
        'age',
        'sex',
        'bmi',
        'children',
        'smoker',
        'region'
    ])

    scaled = scaler.transform(values)

    prediction = model.predict(scaled)

    return {
        "prediction": int(prediction[0])
    }