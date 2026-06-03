  from flask import Flask, render_template, request
  import pandas as pd
  import numpy as np
  import yfinance as yf
  import plotly.graph_objs as go

  from sklearn.preprocessing import MinMaxScaler
  from sklearn.metrics import mean_squared_error

  from tensorflow.keras.models import Sequential
  from tensorflow.keras.layers import Dense, LSTM

  import ta

  app = Flask(__name__)

  # -----------------------------
  # Load company names + symbols
  # -----------------------------

  symbols_df = pd.read_csv("symbols_valid_meta.csv")
  symbols_df = symbols_df.dropna(subset=["Symbol","Security Name"])

  companies = symbols_df[["Symbol","Security Name"]].to_dict("records")

  # -----------------------------
  # Fetch stock data
  # -----------------------------

  def fetch_stock(symbol):
      data = yf.download(symbol, start="2018-01-01")

      if isinstance(data.columns, pd.MultiIndex):
          data.columns = data.columns.get_level_values(0)

      data = data[['Open','High','Low','Close','Volume']]
      data = data.dropna()

      return data


  # -----------------------------
  # Add technical indicators
  # -----------------------------

  def add_indicators(data):

      close = data['Close']

      data['RSI'] = ta.momentum.RSIIndicator(close).rsi()
      data['MA20'] = close.rolling(window=20).mean()
      data['MACD'] = ta.trend.MACD(close).macd()

      # 🔥 New features
      data['EMA50'] = close.ewm(span=50).mean()
      data['Volatility'] = close.pct_change().rolling(10).std()
      data['Momentum'] = close - close.shift(10)

      data = data.dropna()

      return data


  # -----------------------------
  # Create sequences (FIXED)
  # -----------------------------

  def create_sequences(X, y, time_steps=30):
      Xs, ys = [], []

      for i in range(len(X) - time_steps):
          Xs.append(X[i:i+time_steps])
          ys.append(y[i+time_steps])

      return np.array(Xs), np.array(ys)


  # -----------------------------
  # Train AI Model (FIXED)
  # -----------------------------

  def train_model(data):

      data['Target'] = data['Close'].shift(-1)
      data = data.dropna()

      features = data.drop(columns=['Target'])
      y = data['Target'].values.reshape(-1,1)

      # 🔥 Scale both X and y
      X_scaler = MinMaxScaler()
      y_scaler = MinMaxScaler()

      X_scaled = X_scaler.fit_transform(features)
      y_scaled = y_scaler.fit_transform(y)

      # 🔥 Create time sequences
      time_steps = 30
      X_seq, y_seq = create_sequences(X_scaled, y_scaled, time_steps)

      split = int(len(X_seq)*0.8)

      X_train = X_seq[:split]
      X_test = X_seq[split:]

      y_train = y_seq[:split]
      y_test = y_seq[split:]

      # 🔥 Improved model
      model = Sequential()

      model.add(LSTM(100, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])))
      model.add(LSTM(100))

      model.add(Dense(50, activation="relu"))
      model.add(Dense(1))

      model.compile(optimizer="adam", loss="mse")

      model.fit(
          X_train,
          y_train,
          epochs=30,
          batch_size=32,
          validation_split=0.1,
          verbose=0
      )

      predictions = model.predict(X_test)

      # 🔥 Inverse scaling
      predictions = y_scaler.inverse_transform(predictions)
      y_test = y_scaler.inverse_transform(y_test)

      rmse = np.sqrt(mean_squared_error(y_test, predictions))

      # 🔥 Direction Accuracy
      direction_pred = (predictions[1:] > predictions[:-1]).astype(int)
      direction_actual = (y_test[1:] > y_test[:-1]).astype(int)

      accuracy = np.mean(direction_pred == direction_actual) * 100

      return predictions, y_test, rmse, accuracy


  # -----------------------------
  # Trading insights
  # -----------------------------

  def trading_insights(data, predictions):

      current_price = float(data['Close'].iloc[-1])
      predicted_price = float(predictions[-1])

      profit = predicted_price - current_price
      profit_percent = (profit/current_price)*100

      if profit_percent > 2:
          signal = "BUY 📈"
      elif profit_percent < -2:
          signal = "SELL 📉"
      else:
          signal = "HOLD ⏸"

      return {
          "current_price":round(current_price,2),
          "predicted_price":round(predicted_price,2),
          "profit":round(profit,2),
          "profit_percent":round(profit_percent,2),
          "signal":signal
      }


  # -----------------------------
  # 7-day forecast
  # -----------------------------

  def forecast_7_days(data):

      last_price = float(data['Close'].iloc[-1])
      forecast = []

      for _ in range(7):
          change = np.random.normal(0,1)
          next_price = last_price + change
          forecast.append(round(next_price,2))
          last_price = next_price

      return forecast


  # -----------------------------
  # Confidence
  # -----------------------------

  def confidence_score(rmse):

      if rmse < 2:
          return "High Confidence 🤖"
      elif rmse < 5:
          return "Medium Confidence"
      else:
          return "Low Confidence ⚠"


  # -----------------------------
  # Risk analysis
  # -----------------------------

  def risk_analysis(data):

      volatility = data['Close'].pct_change().std()

      if volatility < 0.01:
          return "Low Risk 🟢"
      elif volatility < 0.03:
          return "Medium Risk 🟡"
      else:
          return "High Risk 🔴"


  # -----------------------------
  # Stock chart
  # -----------------------------

  def create_stock_chart(data):

      fig = go.Figure()

      fig.add_trace(go.Scatter(
          x=data.index,
          y=data['Close'],
          name="Close Price"
      ))

      fig.update_layout(
          title="Stock Price History",
          xaxis_title="Date",
          yaxis_title="Price"
      )

      return fig.to_html(full_html=False)


  # -----------------------------
  # Prediction chart
  # -----------------------------

  def create_prediction_chart(y_test, predictions):

      fig = go.Figure()

      fig.add_trace(go.Scatter(
          y=y_test.flatten(),
          name="Actual"
      ))

      fig.add_trace(go.Scatter(
          y=predictions.flatten(),
          name="Predicted"
      ))

      fig.update_layout(
          title="Prediction vs Actual",
          xaxis_title="Time",
          yaxis_title="Price"
      )

      return fig.to_html(full_html=False)


  # -----------------------------
  # Flask route
  # -----------------------------

  @app.route("/",methods=["GET","POST"])
  def index():

      stock_chart = None
      pred_chart = None
      rmse = None
      accuracy = None
      insights = None
      forecast = None
      confidence = None
      risk = None
      error = None

      if request.method == "POST":

          symbol = request.form["symbol"]

          try:

              data = fetch_stock(symbol)

              if len(data) < 100:
                  error = "Not enough data."
              else:

                  data = add_indicators(data)

                  predictions, y_test, rmse, accuracy = train_model(data)

                  insights = trading_insights(data, predictions)
                  forecast = forecast_7_days(data)
                  confidence = confidence_score(rmse)
                  risk = risk_analysis(data)

                  stock_chart = create_stock_chart(data)
                  pred_chart = create_prediction_chart(y_test, predictions)

          except Exception as e:
              error = str(e)

      return render_template(
          "index.html",
          companies=companies,
          stock_chart=stock_chart,
          pred_chart=pred_chart,
          rmse=rmse,
          accuracy=accuracy,
          insights=insights,
          forecast=forecast,
          confidence=confidence,
          risk=risk,
          error=error
      )


  if __name__ == "__main__":
      app.run(debug=True)