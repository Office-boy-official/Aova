"""
Aim: Building a deep learning model for time series forecasting or anomaly detection.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.layers import Dense, Input, LSTM
from tensorflow.keras.models import Sequential


def create_sequences(scaled_data: np.ndarray, window_size: int = 10) -> tuple[np.ndarray, np.ndarray]:
    features, targets = [], []
    for i in range(len(scaled_data) - window_size):
        features.append(scaled_data[i : i + window_size, 0])
        targets.append(scaled_data[i + window_size, 0])
    x = np.array(features)
    y = np.array(targets)
    return x.reshape(x.shape[0], x.shape[1], 1), y


def main() -> None:
    data = pd.DataFrame(np.sin(np.linspace(0, 100, 1000)), columns=["value"])
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)

    x, y = create_sequences(scaled_data, window_size=10)
    train_size = int(len(x) * 0.8)
    x_train, x_test = x[:train_size], x[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]

    model = Sequential(
        [
            Input(shape=(x_train.shape[1], 1)),
            LSTM(50),
            Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mse")
    model.fit(x_train, y_train, epochs=10, batch_size=32, verbose=0)

    predictions = scaler.inverse_transform(model.predict(x_test))
    y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1))

    mse = float(np.mean((y_test_actual - predictions) ** 2))
    print(f"Test MSE: {mse:.6f}")

    plt.figure(figsize=(10, 5))
    plt.plot(y_test_actual, label="True")
    plt.plot(predictions, label="Predicted")
    plt.title("LSTM Time Series Forecasting")
    plt.xlabel("Time Step")
    plt.ylabel("Value")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
