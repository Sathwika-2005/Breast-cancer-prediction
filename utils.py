import joblib
import os
import pandas as pd
from sklearn.datasets import load_breast_cancer

MODEL_PATH = "model.pkl"


def load_data():
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target)
    return X, y, data


def load_model():
    if os.path.exists(MODEL_PATH):
        payload = joblib.load(MODEL_PATH)
        return payload
    return None
