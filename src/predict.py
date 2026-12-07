# predict.py
# Use the saved model to predict if a new applicant is Risky or Not Risky.

import numpy as np
import pandas as pd

from src import config
from src.utils import load_model


def predict(data):
    """data = one applicant (dictionary) or many applicants (DataFrame)."""
    saved = load_model(config.MODEL_PATH)
    model = saved["model"]
    threshold = saved["threshold"]

    if isinstance(data, dict):
        df = pd.DataFrame([data])
    else:
        df = data.copy()

    probability = model.predict_proba(df)[:, 1]
    df["risk_probability"] = probability.round(4)
    df["result"] = np.where(probability >= threshold, "Risky", "Not Risky")
    return df


if __name__ == "__main__":
    # small demo: predict the first 5 rows of the clean data
    sample = pd.read_csv(config.CLEAN_DATA_PATH).drop(columns=[config.TARGET]).head(5)
    print(predict(sample)[["risk_probability", "result"]])