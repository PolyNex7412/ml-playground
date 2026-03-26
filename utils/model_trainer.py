import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, roc_curve, auc,
    mean_squared_error, r2_score, mean_absolute_error,
)

CLASSIFICATION_MODELS = {
    "Logistic Regression": LogisticRegression,
    "Decision Tree": DecisionTreeClassifier,
    "Random Forest": RandomForestClassifier,
    "SVM": SVC,
    "kNN": KNeighborsClassifier,
}

REGRESSION_MODELS = {
    "Linear Regression": LinearRegression,
    "Ridge": Ridge,
    "Lasso": Lasso,
    "Decision Tree": DecisionTreeRegressor,
    "Random Forest": RandomForestRegressor,
    "SVR": SVR,
    "kNN": KNeighborsRegressor,
}


def get_scaler(name):
    return {"StandardScaler": StandardScaler(), "MinMaxScaler": MinMaxScaler()}.get(name)


def train_models(X, y, task, selected_models, model_params, scaler_name, test_size, random_state=42):
    stratify = y if task == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )

    scaler = get_scaler(scaler_name)
    if scaler:
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

    model_dict = CLASSIFICATION_MODELS if task == "classification" else REGRESSION_MODELS
    results = {}

    for name in selected_models:
        cls = model_dict[name]
        params = dict(model_params.get(name, {}))

        if name == "SVM" and task == "classification":
            params["probability"] = True

        model = cls(**params)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        result = {
            "model": model,
            "y_test": y_test,
            "y_pred": y_pred,
            "X_test": X_test,
            "X_train": X_train,
        }

        if task == "classification":
            result["metrics"] = {
                "Accuracy": accuracy_score(y_test, y_pred),
                "Precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
                "Recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
                "F1 Score": f1_score(y_test, y_pred, average="weighted", zero_division=0),
            }
            result["confusion_matrix"] = confusion_matrix(y_test, y_pred)
            # ROC: binary only
            n_classes = len(np.unique(y))
            if n_classes == 2 and hasattr(model, "predict_proba"):
                y_prob = model.predict_proba(X_test)[:, 1]
                fpr, tpr, _ = roc_curve(y_test, y_prob)
                result["roc"] = {"fpr": fpr, "tpr": tpr, "auc": auc(fpr, tpr)}
        else:
            mse = mean_squared_error(y_test, y_pred)
            result["metrics"] = {
                "R²": r2_score(y_test, y_pred),
                "MAE": mean_absolute_error(y_test, y_pred),
                "RMSE": float(np.sqrt(mse)),
            }

        # Feature importance / coefficients
        if hasattr(model, "feature_importances_"):
            result["feature_importance"] = model.feature_importances_
        elif hasattr(model, "coef_"):
            coef = model.coef_
            if coef.ndim > 1:
                coef = np.abs(coef).mean(axis=0)
            result["feature_importance"] = np.abs(coef)

        results[name] = result

    return results
