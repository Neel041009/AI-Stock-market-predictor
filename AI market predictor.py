import streamlit as st
import sqlite3
import yfinance as yf
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# =========================
# SESSION STATE
# =========================
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
    st.session_state.username = ""

# =========================
# DATABASE
# =========================
conn = sqlite3.connect("ai_trader.db", check_same_thread=False)
cursor = conn.cursor()

cursor.execute("CREATE TABLE IF NOT EXISTS users (username TEXT, password TEXT)")
cursor.execute("CREATE TABLE IF NOT EXISTS watchlist (username TEXT, stock TEXT)")

# =========================
# AUTH FUNCTIONS
# =========================
def login(username, password):
    cursor.execute("SELECT * FROM users WHERE username=? AND password=?", (username, password))
    return cursor.fetchone()

def signup(username, password):
    cursor.execute("INSERT INTO users VALUES (?,?)", (username, password))
    conn.commit()

# =========================
# CURRENCY HANDLER
# =========================
def get_currency_and_price(stock, price):
    usd_to_inr = 93

    # Indian Stocks
    if stock.endswith(".NS") or stock.endswith(".BO"):
        return "₹", price
    
    # US Stocks → Convert to INR
    else:
        return "₹", price * usd_to_inr

# =========================
# AI MODEL
# =========================
def train_model(data):
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(data)

    X, y = [], []
    for i in range(60, len(scaled)):
        X.append(scaled[i-60:i, 0])
        y.append(scaled[i, 0])

    X, y = np.array(X), np.array(y)

    if len(X) == 0:
        return None, None

    X = X.reshape(X.shape[0], X.shape[1], 1)

    model = Sequential()
    model.add(LSTM(50, return_sequences=True, input_shape=(X.shape[1],1)))
    model.add(LSTM(50))
    model.add(Dense(1))

    model.compile(optimizer='adam', loss='mse')
    model.fit(X, y, epochs=3, verbose=0)

    return model, scaler

# =========================
# PREDICT
# =========================
def predict(stock):
    try:
        df = yf.download(stock, period="1y")

        if df.empty:
            return None

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        model, scaler = train_model(df[['Close']].values)

        if model is None:
            return None

        last_60 = scaler.transform(df[['Close']].values)[-60:]
        last_60 = last_60.reshape(1, 60, 1)

        pred = model.predict(last_60)
        price = scaler.inverse_transform(pred)[0][0]

        last_price = float(df['Close'].iloc[-1])

        return price, df, last_price

    except:
        return None

# =========================
# SIGNAL GENERATOR
# =========================
def get_signal(pred, last):
    if pred > last:
        return "🟢 BUY"
    elif pred < last:
        return "🔴 SELL"
    else:
        return "🟡 HOLD"

# =========================
# CHART
# =========================
def plot_chart(df):
    fig = go.Figure()

    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df['Open'],
        high=df['High'],
        low=df['Low'],
        close=df['Close']
    ))

    fig.update_layout(
        title="📊 Candlestick Chart",
        xaxis_rangeslider_visible=False
    )

    return fig

# =========================
# UI
# =========================
st.set_page_config(layout="wide")
st.title("🚀 AI Market predictor")

menu = ["Login", "Signup"]
choice = st.sidebar.selectbox("Menu", menu)

# =========================
# SIGNUP
# =========================
if choice == "Signup":
    st.subheader("Create Account")
    u = st.text_input("Username")
    p = st.text_input("Password", type="password")

    if st.button("Signup"):
        signup(u, p)
        st.success("Account Created ✅")

# =========================
# LOGIN
# =========================
elif choice == "Login":
    st.subheader("Login")
    u = st.text_input("Username")
    p = st.text_input("Password", type="password")

    if st.button("Login"):
        if login(u, p):
            st.session_state.logged_in = True
            st.session_state.username = u
        else:
            st.error("Invalid Login")

# =========================
# DASHBOARD
# =========================
if st.session_state.logged_in:

    st.sidebar.success(f"👤 {st.session_state.username}")
    
    if st.sidebar.button("Logout"):
        st.session_state.logged_in = False

    st.subheader("📈 Smart Trading Dashboard")

    stock = st.text_input("Enter Stock (RELIANCE.NS, TCS.NS, AAPL)")

    if st.button("Run AI Analysis"):
        result = predict(stock)

        if result is None:
            st.error("Invalid Stock ❌")
        else:
            price, df, last_price = result

            signal = get_signal(price, last_price)

            # 💱 Currency Conversion
            symbol1, last_price_display = get_currency_and_price(stock, last_price)
            symbol2, pred_price_display = get_currency_and_price(stock, price)

            col1, col2, col3 = st.columns(3)

            col1.metric("Last Price", f"{symbol1}{last_price_display:.2f}")
            col2.metric("Predicted", f"{symbol2}{pred_price_display:.2f}")
            col3.metric("AI Signal", signal)

            st.plotly_chart(plot_chart(df), use_container_width=True)

            # Optional USD display for US stocks
            if not stock.endswith(".NS") and not stock.endswith(".BO"):
                st.info(f"💱 USD Price: ${last_price:.2f} | INR: ₹{last_price*93:.2f}")

            # AI Insight
            st.subheader("🧠 AI Insight")
            if "BUY" in signal:
                st.success("Market shows upward trend. Potential buying opportunity.")
            elif "SELL" in signal:
                st.error("Market may decline. Consider selling or avoiding entry.")
            else:
                st.warning("Market is sideways. Wait for confirmation.")

    # =========================
    # WATCHLIST
    # =========================
    st.subheader("📌 Watchlist")

    if st.button("Add Stock"):
        cursor.execute("INSERT INTO watchlist VALUES (?,?)", (st.session_state.username, stock))
        conn.commit()

    cursor.execute("SELECT stock FROM watchlist WHERE username=?", (st.session_state.username,))
    data = cursor.fetchall()

    for s in data:
        st.write("•", s[0])

else:
    st.warning("🔐 Please login to continue")