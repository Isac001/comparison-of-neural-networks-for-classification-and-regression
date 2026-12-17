import numpy as np

from sklearn.metrics import (
    accuracy_score,
    mean_squared_error,
    precision_recall_fscore_support
)

from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from src.data.preprocessing_classification import (
    create_preprocessor as create_classification_preprocessor
)

from src.data.preprocessing_regression import (
    create_regression_pipeline
)

from src.experiments.splitting import (
    create_classification_cv,
    create_regression_cv
)


# ==================================================
# FUNÇÃO GERAL DE BUSCA EM GRADE
# ==================================================

def _search(
    model,
    param_grid,
    prefix,
    cv,
    scoring,
    X_train,
    y_train
):
   
    grid = {
        f"{prefix}{name}": values
        for name, values in param_grid.items()
    }

    search = GridSearchCV(

        estimator=model,

        param_grid=grid,

        cv=cv,

        scoring=scoring,

        n_jobs=-1,

        error_score="raise",

        refit=True

    )

    search.fit(
        X_train,
        y_train
    )

    return search


# ==================================================
# CLASSIFICAÇÃO
# ==================================================

def run_classification_grid_search(
    model_class,
    param_grid,
    X_train,
    y_train
):
    
    pipeline = Pipeline([

        (
            "preprocessor",
            create_classification_preprocessor(X_train)
        ),

        (
            "model",
            model_class()
        )

    ])

    return _search(

        model=pipeline,

        param_grid=param_grid,

        prefix="model__",

        cv=create_classification_cv(),

        scoring="accuracy",

        X_train=X_train,

        y_train=y_train

    )


def compute_classification_metrics(
    y_true,
    y_pred
):

    precision, recall, f1, _ = (
        precision_recall_fscore_support(

            y_true,

            y_pred,

            average="macro",

            zero_division=0

        )
    )

    return {

        "accuracy": accuracy_score(
            y_true,
            y_pred
        ),

        "precision": precision,

        "recall": recall,

        "f1": f1

    }


# ==================================================
# REGRESSÃO
# ==================================================

def run_regression_grid_search(
    model_class,
    param_grid,
    X_train,
    y_train
):
    
    pipeline = create_regression_pipeline(
        X_train,
        model_class()
    )

    return _search(

        model=pipeline,

        param_grid=param_grid,

        prefix="model__",

        cv=create_regression_cv(
            y_train,
            n_splits=5,
            random_state=42
        ),

        scoring="neg_mean_squared_error",

        X_train=X_train,

        y_train=y_train

    )


def compute_regression_metrics(
    y_true,
    y_pred
):

    mse = mean_squared_error(
        y_true,
        y_pred
    )

    rmse = np.sqrt(mse)

    return {

        "mse": mse,

        "rmse": rmse

    }