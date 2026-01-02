import os
os.environ["KERAS_BACKEND"] = "torch"
import numpy as np
import joblib
from keras.models import Sequential, Model
from keras.layers import LSTM, Dense, Dropout, Input
from sklearn.svm import SVC
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import accuracy_score

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from datetime import datetime

from dotenv import load_dotenv, find_dotenv

# device = torch.device('cpu')
load_dotenv(find_dotenv())

lstm_model_name = "market_lstm_model"
svm_model_name = "market_svm_model"

API_KEY = os.getenv("ALPACA_API_KEY")
SECRET_KEY = os.getenv("ALPACA_SECRET_KEY")
client = StockHistoricalDataClient(API_KEY, SECRET_KEY)

request_params = StockBarsRequest(
    symbol_or_symbols="AAPL",
    timeframe=TimeFrame.Minute,
    start=datetime(2025, 1, 1)
)

bars = client.get_stock_bars(request_params)
df = bars.df
features = df[['open', 'high', 'low', 'close', 'volume']].values

# Normalizing
scaler = MinMaxScaler(feature_range=(-1, 1))
scaled_data = scaler.fit_transform(features)

"""
=======================
LSTM MODEL
=======================
"""
def create_sequences(data, seq_length):
    x, y = [], []
    for i in range(len(data) - seq_length):
        # The 'window' of [seq_length] hours
        x.append(data[i : i + seq_length])
        
        # The 'target': 1 if price went up, -1 if down
        label = 1 if data[i + seq_length, 3] > data[i + seq_length - 1, 3] else -1
        y.append(label)
        
    return np.array(x), np.array(y)

X_train, Y_train = create_sequences(scaled_data, seq_length=2)
# Resulting X_train shape: (n, 60, 5)

print("Training LSTM Model.")
lstm_model = Sequential([
    Input(shape=(60, 5)), 
    LSTM(64, return_sequences=False, name="lstm_layer"),
    Dropout(0.2), 
    Dense(32, activation='relu'),
    Dense(5) 
])

lstm_model.compile(optimizer='adam', loss='mse')
lstm_model.fit(X_train, X_train[:, -1, :], epochs=2, batch_size=8, validation_split=0.1)

print("Successfully trained LSTM. \nNow getting inference.")
lstm_features = lstm_model.predict(X_train)

"""
=======================
SVM MODEL
=======================
"""

print("Now training SVM model.")
svm_scaler = StandardScaler()
scaled_feature_data = svm_scaler.fit_transform(lstm_features)

svm_classifier = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True)
svm_classifier.fit(scaled_feature_data, Y_train)

print("All Models Successfully Trained.\nReady for inference.")
print(f"Saving Models to files. \nLSTM: {lstm_model_name}.keras\nSVM: {svm_model_name}.pkl")

lstm_model.save(lstm_model_name+".keras")
joblib.dump(svm_classifier, svm_model_name+".pkl")
joblib.dump(svm_scaler, "data_scaler.pkl")

print("All models saved successfully.")

def predict_trade(new_data_sequence):
    # a. Extract LSTM features
    feat = lstm_model.predict(new_data_sequence)
    # b. Scale
    feat_scaled = scaler.transform(feat)
    # c. SVM Prediction
    prediction = svm_classifier.predict(feat_scaled)
    return prediction

