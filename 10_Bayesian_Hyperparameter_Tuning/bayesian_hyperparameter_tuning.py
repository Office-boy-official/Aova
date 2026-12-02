"""
Aim: Using advanced optimization techniques like evolutionary algorithms or Bayesian optimization for hyperparameter tuning.
"""

from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from skopt import BayesSearchCV
from skopt.space import Integer, Real


def main() -> None:
    data = load_iris()
    x, y = data.data, data.target

    model = RandomForestClassifier(random_state=42)

    param_space = {
        "n_estimators": Integer(10, 200),
        "max_depth": Integer(1, 20),
        "min_samples_split": Real(0.01, 0.3),
        "min_samples_leaf": Integer(1, 10),
        "max_features": Real(0.1, 1.0),
    }

    opt = BayesSearchCV(
        estimator=model,
        search_spaces=param_space,
        n_iter=20,
        cv=5,
        n_jobs=1,
        random_state=42,
    )

    opt.fit(x, y)

    print("Best Parameters:", opt.best_params_)
    print("Best Cross-Validation Score:", opt.best_score_)


if __name__ == "__main__":
    main()
