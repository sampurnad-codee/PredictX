
import joblib

model_path = "models/predictx_model.pkl"

print("Loading PredictX model...")

try:
    model = joblib.load(model_path)
    print("SUCCESS! PredictX model loaded!")
    print("Model type:", type(model))

except Exception as error:
    print("MODEL LOADING FAILED")
    print("Error:", error)
