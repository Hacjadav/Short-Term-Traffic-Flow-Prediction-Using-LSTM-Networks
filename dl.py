import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# =====================================================
# 1. DATA GENERATION (Synthetic Traffic Dataset)
# =====================================================
np.random.seed(42)

time_steps = 1000
time = np.arange(time_steps)

traffic_flow = (
    50
    + 10 * np.sin(0.02 * time)       # daily traffic pattern
    + 5 * np.sin(0.005 * time)       # weekly trend
    + np.random.normal(0, 3, time_steps)
)

traffic_flow = traffic_flow.reshape(-1, 1)

data = pd.DataFrame(traffic_flow, columns=["Traffic_Flow"])

# =====================================================
# 2. NORMALIZATION
# =====================================================
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(data)

# =====================================================
# 3. SEQUENCE CREATION
# =====================================================
def create_sequences(data, window_size=20):
    X, y = [], []
    for i in range(len(data) - window_size):
        X.append(data[i:i+window_size])
        y.append(data[i+window_size])
    return np.array(X), np.array(y)

X, y = create_sequences(scaled_data, window_size=20)

# =====================================================
# 4. TRAIN-TEST SPLIT
# =====================================================
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# =====================================================
# 5. STACKED LSTM MODEL
# =====================================================
model = Sequential()

model.add(LSTM(64, return_sequences=True, input_shape=(X.shape[1], 1)))
model.add(Dropout(0.2))

model.add(LSTM(64, return_sequences=False))
model.add(Dropout(0.2))

model.add(Dense(32, activation="relu"))
model.add(Dense(1))

model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)

model.summary()

# =====================================================
# 6. CALLBACKS
# =====================================================
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    "best_model.keras",
    monitor="val_loss",
    save_best_only=True
)

# =====================================================
# 7. TRAINING
# =====================================================
history = model.fit(
    X_train,
    y_train,
    epochs=40,
    batch_size=32,
    validation_data=(X_test, y_test),
    callbacks=[early_stop, checkpoint]
)

# =====================================================
# 8. PREDICTION
# =====================================================
predictions = model.predict(X_test)

predictions_inverse = scaler.inverse_transform(predictions)
actual_inverse = scaler.inverse_transform(y_test)

# =====================================================
# 9. EVALUATION METRICS
# =====================================================
mse = mean_squared_error(actual_inverse, predictions_inverse)
mae = mean_absolute_error(actual_inverse, predictions_inverse)
rmse = np.sqrt(mse)
r2 = r2_score(actual_inverse, predictions_inverse)

print("\n===== MODEL PERFORMANCE =====")
print(f"MSE  : {mse:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"MAE  : {mae:.2f}")
print(f"R2   : {r2:.3f}")

# =====================================================
# 10. VISUALIZATION
# =====================================================
plt.figure(figsize=(12, 5))
plt.plot(actual_inverse, label="Actual Traffic Flow")
plt.plot(predictions_inverse, label="Predicted Traffic Flow")
plt.title("Traffic Congestion Prediction using Stacked LSTM")
plt.xlabel("Time Steps")
plt.ylabel("Traffic Volume")
plt.legend()
plt.show()

# =====================================================
# 11. TRAINING LOSS CURVE
# =====================================================
plt.figure(figsize=(8, 4))
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("Model Loss Convergence")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.show()
