from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

# 1. Khởi tạo App và Load model
app = FastAPI()
model = joblib.load('lead_model_v3.pkl')

# 2. Định nghĩa cấu trúc dữ liệu nhận từ Spring Boot
class CustomerRequest(BaseModel):
    price_diff: float
    area_diff: float
    ward_match: int

@app.get("/")
def home():
    return {"status": "AI Service is running"}

@app.post("/predict")
def predict(request: CustomerRequest):
    # Chuyển dữ liệu sang mảng numpy
    input_data = np.array([[request.price_diff, request.area_diff, request.ward_match]])
    
    # Dự đoán xác suất (Probability)
    # [0] là xác suất 0 (không tiềm năng), [1] là xác suất 1 (tiềm năng)
    probability = model.predict_proba(input_data)[0][1]
    
    # Trả về kết quả cho Spring Boot
    print(f"--- SERVER NHẬN ĐƯỢC: {request.dict()}")

    return {
        "score": round(float(probability), 2),
        "label": "HOT" if probability > 0.75 else "WARM" if probability > 0.4 else "COLD"
    }