import asyncio, joblib, keras, numpy as np, os
from collections import deque
from datetime import datetime, timedelta

from alpaca.data.live import StockDataStream
from alpaca.data.requests import StockBarsRequest
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.timeframe import TimeFrame

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import TakeProfitRequest, StopLossRequest
from alpaca.common.exceptions import APIError

from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())
API_KEY = os.getenv("ALPACA_API_KEY")
SECRET_KEY = os.getenv("ALPACA_SECRET_KEY")

lstm_model_name = "market_lstm_model"
svm_model_name = "market_svm_model"
lstm_model = keras.models.load_model(lstm_model_name+".keras")
svm_model = joblib.load(svm_model_name+".pkl")
data_scaler = joblib.load("data_scaler.pkl")

client = TradingClient(API_KEY, SECRET_KEY, paper=True)
window = deque(maxlen=60)
SYMBOL = "AAPL"
trade_quantity = 1
error_count = 0
max_errors = 5

async def handle_bar_data(bar):
    try:
        print(f"New data for {bar.symbol}: Close {bar.close}.")

        new_data = [bar.open, bar.high, bar.low, bar.close, bar.volume]
        window.append(new_data)

        if len(window) < 60: return

        obs = data_scaler.transform(np.array(window))
        features = lstm_model.predict(obs.reshape(1, 60, 5), verbose=0)
        prediction = svm_model.predict(features)[0]

        await execute_trade(prediction, SYMBOL, trade_quantity)

    except ValueError as ve:
        # Usually triggered by the Scaler if data is NaN or infinite
        print(f"Skipping bar due to math error: {ve}")
        
    except Exception as e:
        print(f"Error processing bar: {e}")

async def execute_trade(prediction, symbol="AAPL", quantity=1):
    if prediction == 1: 
        # BUY REQUEST
        buy_order = MarketOrderRequest(
            symbol=symbol,
            qty=quantity,
            side=OrderSide.BUY,
            time_in_force=TimeInForce.GTC
            # take_profit=TakeProfitRequest(limit_price=200)
        )
        order = client.submit_order(order_data=buy_order)
        print(f"+++ BUY Order Submitted: {order.id}.")

    else: 
        # SELL REQUEST
        try:
            position = client.get_open_position(symbol)

            if (position.qty < quantity):
                quantity = position.qty
                print(f"Quantity insufficient. Submitting Partial Sell Quantity: {quantity}.")

            sell_order = MarketOrderRequest(
                symbol=symbol,
                qty=quantity,
                side=OrderSide.SELL,
                time_in_force=TimeInForce.GTC
            )
            order = client.submit_order(order_data=sell_order)
            print(f"--- SELL Order Submitted: {order.id}.")
        except APIError as err:
            if "position does not exist" in str(e):
                print(f"Sell signal recieved for {symbol}, but no position found. Ignoring request.")
            else:
                print(f"Unexpected error occured: {err}")

async def main():
    hist_client = StockHistoricalDataClient(API_KEY, SECRET_KEY)
    hist_request = StockBarsRequest(
        symbol_or_symbols=SYMBOL,
        timeframe=TimeFrame.Minute,
        start=datetime.now()-timedelta(minutes=120)
    )
    history = hist_client.get_stock_bars(hist_request)
    for bar in history[SYMBOL][-60:]:
        window.append([bar.open, bar.high, bar.low, bar.close, bar.volume])

    print(f"Window prime with {len(window)} historical bars.")

    try:
        stream = StockDataStream(API_KEY, SECRET_KEY)

        stream.subscribe_bars(handle_bar_data, SYMBOL)
        print("Now listening...")
        await stream._run_forever()

    except ConnectionError:
        print("Internet Connection Lost! Restarting in 30 seconds...")
        await asyncio.sleep(30)
        await main()

    except Exception as e:
        print(f"A critical error occurred: {e}")
        raise

if __name__ == "__main__":
    while True:
        try:
            asyncio.run(main())
            # If error occurs is one-off then will reset counter
            error_count = 0
        except KeyboardInterrupt:
            print("Bot manually stopped by user.")
            break
        except Exception as e:
            print(f"Main loop crashed. Error: {e}")
            error_count += 1
            if (error_count > max_errors):
                print(f"Errors exceed {max_errors}, shutting bot down...")
                break
            print("Rebooting bot in 10 seconds...")
            import time
            time.sleep(10)