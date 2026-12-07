# data_loader.py
# Read the data and split it into train and test parts.

import os
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config
from src.utils import get_logger

logger = get_logger(__name__)


def load_data():
    """Read the raw csv file."""
    df = pd.read_csv(config.RAW_DATA_PATH)
    logger.info(f"Data loaded. Shape: {df.shape}")
    return df


def save_clean_data(df):
    """Save the cleaned data in the processed folder."""
    os.makedirs(os.path.dirname(config.CLEAN_DATA_PATH), exist_ok=True)
    df.to_csv(config.CLEAN_DATA_PATH, index=False)
    logger.info(f"Clean data saved to {config.CLEAN_DATA_PATH}")


def split_data(df):
    """Split into X (features) and y (target), then into train and test."""
    X = df.drop(columns=[config.TARGET])
    y = df[config.TARGET]

    # stratify=y keeps the same risky / not risky ratio in train and test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )
    logger.info(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    return X_train, X_test, y_train, y_test