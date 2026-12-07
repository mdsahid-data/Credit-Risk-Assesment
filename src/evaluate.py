# evaluate.py
# Check the final model on the test data (data the model has never seen).

from sklearn.metrics import (average_precision_score, classification_report,
                             confusion_matrix, roc_auc_score)

from src.utils import get_logger

logger = get_logger(__name__)


def evaluate_model(model, X_test, y_test, threshold):
    """Print the test results and count the mistakes of the model."""
    # probability of being risky, then apply our threshold
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    roc_auc = roc_auc_score(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)
    logger.info(f"Test ROC-AUC: {roc_auc:.4f}")
    logger.info(f"Test PR-AUC: {pr_auc:.4f}")
    logger.info("Classification report:\n" + classification_report(y_test, y_pred))

    # confusion matrix: tn = correct safe, fp = safe marked risky,
    #                   fn = risky marked safe, tp = correct risky
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    logger.info(f"Confusion matrix -> TN: {tn}, FP: {fp}, FN: {fn}, TP: {tp}")
    logger.info(f"False positives (safe people marked risky): {fp}")
    logger.info(f"False negatives (risky people marked safe): {fn}")