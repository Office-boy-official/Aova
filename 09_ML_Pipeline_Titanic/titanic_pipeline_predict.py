"""
Aim: Implementing a machine learning pipeline for automated feature engineering and model selection.
"""

from pathlib import Path
import pickle
import numpy as np
import pandas as pd


def main() -> None:
    model_path = Path(__file__).resolve().parent / "pipe.pkl"
    with open(model_path, "rb") as model_file:
        pipe = pickle.load(model_file)

    test_input = np.array([2, "male", 31.0, 0, 0, 10.5, "S"], dtype=object).reshape(1, 7)
    columns = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
    test_input_df = pd.DataFrame(test_input, columns=columns)

    prediction = pipe.predict(test_input_df)
    status = "Survived" if int(prediction[0]) == 1 else "Did not survive"
    print(f"Raw Prediction: {prediction}")
    print(f"Interpretation: {status}")


if __name__ == "__main__":
    main()
