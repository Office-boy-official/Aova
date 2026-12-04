from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from skopt import BayesSearchCV
from skopt.space import Integer

X, y = load_iris(return_X_y=True)

model = RandomForestClassifier(random_state=42)

param_space = {
    'n_estimators': Integer(10, 50),
    'max_depth': Integer(1, 5)
}

opt = BayesSearchCV(
    model,
    param_space,
    n_iter=5,
    cv=2,
    n_jobs=1,
    random_state=42
)

opt.fit(X, y)

print("Best Parameters:", opt.best_params_)
print("Best Score:", opt.best_score_)
