# preprocessing.py
# Prepare the data for the model: fill missing values, scale numbers, encode text.
# This is placed inside the model pipeline, so it learns only from training data.

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(X):
    """Return a preprocessor for number columns and text columns."""
    number_columns = X.select_dtypes(include="number").columns.tolist()
    text_columns = X.select_dtypes(exclude="number").columns.tolist()

    # numbers: fill missing with median, then scale
    number_steps = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    # text: fill missing with most common value, then one-hot encode
    text_steps = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("numbers", number_steps, number_columns),
        ("text", text_steps, text_columns),
    ])
    return preprocessor