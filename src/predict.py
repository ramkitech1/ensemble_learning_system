import joblib
import numpy as np

model = joblib.load("models/best_model.pkl")

def predict(data):
    data = np.array(data).reshape(1, -1)
    result = model.predict(data)
    return result


print(predict([30, 40000, 1, 3, 7000]))