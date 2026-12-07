# Credit Risk Assessment System

A machine learning project that predicts whether a loan applicant is **risky (likely to default)** or **not risky**, so risky loans can be reviewed before they are approved. It includes SHAP explanations, a FastAPI backend and a simple web page for real-time risk scoring.

**Live Demo:** [add your Render link here] | **Notebooks:** see the `[notebooks]` folder


## Problem
Banks lose money when loans are not repaid, and approving every applicant is not safe. This project gives each applicant a **default probability** and a final result (High Risk / Low Risk) based on their personal and loan details. The data is imbalanced: only about **22%** of the applicants are high-risk, so accuracy alone is not a good measure and the focus is on PR-AUC, precision and recall of the high-risk class.

## Dataset
- File: `credit_risk_dataset.csv` , about **39K** loan records
- Target: `loan_status` (1 = default / high risk, 0 = not risky)
- Features: person age, income, home ownership, employment length, loan intent, loan grade, loan amount, interest rate, loan percent income, previous default on file, credit history length

## Tools Used
Python, Pandas, NumPy, Scikit-learn, XGBoost, SHAP, FastAPI, Uvicorn, HTML/JavaScript, Joblib, Render

## Project Structure
```
Credit-Risk-Assesment/
├── data/                        # dataset
├── notebooks/                   # EDA and model experiment notebooks
├── models/                      # saved model and threshold
├── reports/                     # SHAP plots
├── src/
│   ├── config.py                # paths and settings
│   ├── utils.py                 # logging, save/load model
│   ├── data_loader.py           # load data, train/test split
│   ├── data_cleaning.py         # remove duplicates, check the target
│   ├── preprocessing.py         # missing values, scaling, encoding
│   ├── train.py                 # compare models, tune XGBoost, choose threshold
│   ├── evaluate.py              # test scores and applicant
├── static/                      # web page (frontend)
├── app.py                       # FastAPI backend
├── main.py                      # runs the whole training pipeline
└── requirements.txt
```

## How the Project Works
1. **Data cleaning:** remove duplicate rows, remove rows with a missing target, and check that the target contains only 0 and 1. Strange values, such as very high ages, are reported in the log and not deleted.
2. **Train/test split:** 80% train and 20% test. The split is stratified, so both parts keep the same share of risky applicants.
3. **Preprocessing:** numbers are filled with the median and scaled. Text columns are filled with the most common value and one-hot encoded. This is inside the pipeline, so test data never leaks into training.
4. **Model comparison:** Logistic Regression, Random Forest and XGBoost are compared with 5-fold cross-validation, ranked by PR-AUC.
5. **Tuning:** XGBoost is tuned with RandomizedSearchCV, scored by PR-AUC.
6. **Threshold:** the cut-off with the best F1 score is chosen on a **separate validation part of the training data**, so the test data is not used to make this decision.
7. **Final test:** the final model is checked once on the test data.
8. **Explainability:** SHAP shows which features push an applicant toward high risk or low risk.
9. **Saving:** the model and the threshold are saved together in one file.

## How to Run
```bash
# 1. create and activate a virtual environment
python -m venv myenv
myenv\Scripts\activate

# 2. install libraries
pip install -r requirements.txt

# 3. put credit_risk_dataset.csv inside the data folder, then train and save the model
python main.py

# 4. start the API and the web page
python -m uvicorn app:app --reload
```
Run all commands from the main project folder. Then open:
- `http://127.0.0.1:8000` for the web page
- `http://127.0.0.1:8000/docs` to test the API in the browser

Settings such as paths, test size, random state and the number of tuning trials are in `src/config.py`.

## API
Endpoint: `POST /predict`

Example request:
```json
{
  "person_age": 30,
  "person_income": 40000,
  "person_home_ownership": "RENT",
  "person_emp_length": 3,
  "loan_intent": "MEDICAL",
  "loan_grade": "D",
  "loan_amnt": 15000,
  "loan_int_rate": 14.5,
  "loan_percent_income": 0.38,
  "cb_person_default_on_file": "N",
  "cb_person_cred_hist_length": 4
}
```
Example response:
```json
{
  "default_probability": [value],
  "default_prediction": [0 or 1],
  "threshold": [value],
  "Result": "[High Risk or Low Risk]"
}
```

## Results
Final model: XGBoost (tuned), evaluated on the test data.

| Metric | Score |
|---|---|
| ROC-AUC | 0.952 |
| PR-AUC | 0.911 |
| Precision (high-risk class) | 98% |
| Recall (high-risk class) | 73% |
| F1 (high-risk class) | [value] |

- Decision threshold: [value]
- False negatives (risky applicants marked safe): [value]
- False positives (safe applicants marked risky): [value]

Model comparison (cross-validation):

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| [XGBoost] | 0.94 | 0.89 | 0.97 | 0.72 | 0.83 |
| [Random Forest] | 0.93 | 0.88 | 0.86 | 0.74 | 0.80 |
| [Logistic Regression] | 0.87 | .71 | 0.54 | 0.77 | 0.64 |

## Explainability (SHAP)
SHAP shows which features push an applicant toward Risky or Not Risky.
- Top features: [for example loan percent income, interest rate, loan grade]
- [One sentence, for example: "A higher loan-to-income ratio increases the risk."]

![SHAP Summary](src/Screenshot%202026-12-07%20090216.png)

## Why These Choices
- **PR-AUC and recall** are the main metrics, because the data is imbalanced and missing a risky applicant is costly.
- **Threshold chosen by F1 on validation data**, instead of the default 0.5 and instead of the test data, which avoids leakage.
- **Pipeline** keeps preprocessing and the model together, so new data is processed exactly like the training data.
- **SHAP** gives the reason behind each prediction, which matters when a bank must explain why an applicant was flagged.

## Limitations
- The threshold is chosen by F1. A real bank would choose it using the cost of each type of mistake.
- No fairness check and no probability calibration yet.
- Very high ages and employment lengths are reported but not removed.
- This is a portfolio project, not a real lending system.

## Future Improvements
- Add a probability calibration step
- Add a fairness check across groups
- Add automated tests
- Add Docker for easier deployment

## Author
MD Sahid Islam | [LinkedIn](https://www.linkedin.com/in/md-sahid-data/) | mdsahid.data@gmail.com