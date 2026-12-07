# utils.py
# Small helper functions: logging and saving/loading the model.

import os
import logging
import joblib

from src import config


def get_logger(name):
    """Create a logger that prints on screen and also writes to a log file."""
    os.makedirs(os.path.dirname(config.LOG_PATH), exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    # add handlers only once, otherwise messages are repeated
    if not logger.handlers:
        message_format = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

        screen_handler = logging.StreamHandler()
        screen_handler.setFormatter(message_format)
        logger.addHandler(screen_handler)

        file_handler = logging.FileHandler(config.LOG_PATH)
        file_handler.setFormatter(message_format)
        logger.addHandler(file_handler)

    return logger


def save_model(obj, path):
    """Save the trained model in a file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(obj, path)


def load_model(path):
    """Load a saved model from a file."""
    return joblib.load(path)