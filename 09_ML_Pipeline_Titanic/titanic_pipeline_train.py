"""
Aim: Implementing a machine learning pipeline for automated feature engineering and model selection.
"""

from pathlib import Path
import pickle
import pandas as pd
from sklearn import set_config
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier


def build_pipeline() -> Pipeline:
    trf1 = ColumnTransformer(
        [
            ("impute_age", SimpleImputer(), [2]),
            ("impute_embarked", SimpleImputer(strategy="most_frequent"), [6]),
        ],
        remainder="passthrough",
    )

    trf2 = ColumnTransformer(
        [
            ("ohe_sex_embarked", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), [1, 3]),
        ],
        remainder="passthrough",
    )

    trf3 = ColumnTransformer(
        [
            ("scale", MinMaxScaler(), slice(0, 10)),
        ]
    )

    trf4 = SelectKBest(score_func=chi2, k=8)
    trf5 = DecisionTreeClassifier(random_state=42)

    return Pipeline(
        [
            ("trf1", trf1),
            ("trf2", trf2),
            ("trf3", trf3),
            ("trf4", trf4),
            ("trf5", trf5),
        ]
    )


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    df = pd.read_csv(base_dir / "train.csv")
    df = df.drop(columns=["PassengerId", "Name", "Ticket", "Cabin"])

    x_train, x_test, y_train, y_test = train_test_split(
        df.drop(columns=["Survived"]),
        df["Survived"],
        test_size=0.2,
        random_state=42,
    )

    set_config(display="diagram")
    pipe = build_pipeline()
    pipe.fit(x_train, y_train)

    y_pred = pipe.predict(x_test)
    test_acc = accuracy_score(y_test, y_pred)
    cv_mean = cross_val_score(pipe, x_train, y_train, cv=5, scoring="accuracy").mean()

    print(f"Pipeline Test Accuracy: {test_acc:.4f}")
    print(f"5-Fold Cross-Validation Accuracy: {cv_mean:.4f}")

    params = {"trf5__max_depth": [1, 2, 3, 4, 5, None]}
    grid = GridSearchCV(pipe, params, cv=5, scoring="accuracy")
    grid.fit(x_train, y_train)

    print(f"GridSearchCV Best Score: {grid.best_score_:.4f}")
    print(f"GridSearchCV Best Parameters: {grid.best_params_}")

    model_path = base_dir / "pipe.pkl"
    with open(model_path, "wb") as model_file:
        pickle.dump(grid.best_estimator_, model_file)

    print(f"Exported trained pipeline to: {model_path}")


if __name__ == "__main__":
    main()
