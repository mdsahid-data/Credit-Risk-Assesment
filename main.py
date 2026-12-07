# main.py
# Runs the whole project step by step.
# How to run (from the main project folder):  python main.py

from src import config
from src.data_cleaning import clean_data
from src.data_loader import load_data, save_clean_data, split_data
from src.evaluate import evaluate_model
from src.train import choose_threshold, compare_models, train_final_model, tune_xgboost
from src.utils import get_logger, save_model

logger = get_logger("main")


def main():
    logger.info("Project started")

    # 1. load and clean the data
    df = load_data()
    df = clean_data(df)
    save_clean_data(df)

    # 2. split into train and test
    X_train, X_test, y_train, y_test = split_data(df)

    # 3. compare models, then tune the best one (XGBoost)
    compare_models(X_train, y_train)
    best_model = tune_xgboost(X_train, y_train)

    # 4. choose threshold and train the final model
    threshold = choose_threshold(best_model, X_train, y_train)
    final_model = train_final_model(best_model, X_train, y_train)

    # 5. check the final model on test data
    evaluate_model(final_model, X_test, y_test, threshold)

    # 6. save the model together with the threshold
    save_model({"model": final_model, "threshold": threshold}, config.MODEL_PATH)
    logger.info(f"Model saved to {config.MODEL_PATH}")
    logger.info("Project finished")


if __name__ == "__main__":
    main()