# data_cleaning.py
# Cleaning steps that we decided in the EDA notebook.

from src import config
from src.utils import get_logger

logger = get_logger(__name__)


def check_quality(df):
    """Count suspicious values. We only report them, we do not delete them."""
    if "person_age" in df.columns:
        logger.info(f"Age below 18: {(df['person_age'] < 18).sum()}")
        logger.info(f"Age above 100: {(df['person_age'] > 100).sum()}")
    if "person_emp_length" in df.columns:
        logger.info(f"Employment length above 60 years: {(df['person_emp_length'] > 60).sum()}")
    if "person_income" in df.columns:
        logger.info(f"Income zero or negative: {(df['person_income'] <= 0).sum()}")
    if "loan_amnt" in df.columns:
        logger.info(f"Loan amount zero or negative: {(df['loan_amnt'] <= 0).sum()}")


def clean_data(df):
    """Run all cleaning steps one by one."""
    rows_before = len(df)

    # Step 1: remove exact duplicate rows
    df = df.drop_duplicates().copy()
    logger.info(f"Duplicates removed: {rows_before - len(df)}")

    # Step 2: remove rows where the target is missing
    df = df.dropna(subset=[config.TARGET]).copy()

    # Step 3: target must contain only 0 and 1
    if set(df[config.TARGET].unique()) != {0, 1}:
        raise ValueError("Target column must contain only 0 and 1")
    df[config.TARGET] = df[config.TARGET].astype(int)

    # Step 4: check for strange values (missing values are handled later in preprocessing)
    check_quality(df)

    logger.info(f"Cleaning done. Final shape: {df.shape}")
    return df