import numpy as np
import joblib

model = joblib.load(
    "../models/model.pkl"
)

scaler = joblib.load(
    "../models/scaler.pkl"
)

sample = np.array([
    [
        0,
        298,
        308,
        1500,
        40,
        120
    ]
])

sample = scaler.transform(sample)

result = model.predict(sample)

if result[0] == 1:
    print("Failure Predicted")
else:
    print("Machine Healthy")