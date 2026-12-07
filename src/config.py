# config.py
# All settings of the project are kept here.
# Run every script from the main project folder, so these paths work.

# ---------- File paths ----------
RAW_DATA_PATH = "Data/RAW/credit_risk_dataset.csv"      # original data
CLEAN_DATA_PATH = "data/processed/final_data.csv"       # data after cleaning
MODEL_PATH = "models/credit_risk_model.joblib"          # saved model
LOG_PATH = "logs/project.log"                           # log file

# ---------- Data ----------
TARGET = "loan_status"      # column we want to predict (1 = risky, 0 = not risky)

# ---------- Settings ----------
RANDOM_STATE = 42           # keeps results the same every time
TEST_SIZE = 0.20            # 20% of data for final testing
VAL_SIZE = 0.20             # 20% of train data for choosing the threshold
CV_FOLDS = 5                # number of folds in cross-validation
SEARCH_N_ITER = 15          # how many combinations RandomizedSearchCV tries