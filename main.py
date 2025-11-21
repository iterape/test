import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import yfinance as yf


class KalmanFilter:
    def __init__(self, F, B, H, Q, R, x0, P0):
        self.F = F
        self.B = B
        self.H = H
        self.Q = Q
        self.R = R
        self.x = x0
        self.P = P0
    
    def predict(self, u):
        self.x = self.F @ self.x + self.B @ u
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x

    def update(self, z):
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I = np.eye(self.P.shape[0])
        self.P = (I - K @ self.H) @ self.P
        return self.x


class Trade:
    def __init__(self,  price, quantity, stop_loss=None, take_profit=None, trade_type='buy'):
        self.price = price
        self.quantity = quantity
        self.stop_loss = stop_loss
        self.take_profit = take_profit
        self.trade_type = trade_type
    
    def check_exit(self, current_price):
        if self.stop_loss and current_price <= self.stop_loss:
            return True
        if self.take_profit and current_price >= self.take_profit:
            return True
        return False
    
    def profit_loss(self, current_price):
        if self.trade_type == 'buy':
            return (current_price - self.price) * self.quantity
        else:
            return (self.price - current_price) * self.quantity
    


if __name__ == "__main__":
    F = np.array([[2, -1], [1, 0]])
    B = np.array([[0], [0]])
    H = np.array([[1, 0]])
    Q = np.array([[1e-5, 0], [0, 1e-5]])
    R= np.array([[0.1]])
    x0 = np.array([[0, 0]]).T
    P0 = np.array([[1, 0], [0, 1]])
    
    kf = KalmanFilter(F, B, H, Q, R, x0, P0)

    # df = pd.read_csv('Brent Spot Price.csv')

    dat = yf.Ticker("AAPL")
    df = dat.history(period='1mo', interval='15m')
    print(df)
    measurements = df['Close'].values.reshape(-1, 1)
    predictions = []
    estimated_states = []

    balance = 10000.0  # Initial balance in USD
    trades = []      # List to store trade details
    trades_made = 0


    for i, z in enumerate(measurements):
        prediction = kf.predict(u=np.array([[0]])).flatten()[0]
        estimated_state = kf.update(z).flatten()[0]

        predictions.append(prediction)
        estimated_states.append(estimated_state)

        error = (estimated_state - z[0]) * (estimated_state - z[0])

        if i < 50 or error > 10:
            continue

        if estimated_state > z[0] * 1.002  and balance >= z[0]:
            trade = Trade(price=z[0], quantity=1, stop_loss=z[0]*1.00, take_profit=z[0]*0.996, trade_type='buy')
            trades.append(trade)
            balance -= z[0]
            trades_made +=1
        
        elif estimated_state < z[0] * 0.998 and balance >= z[0]:
            trade = Trade(price=z[0], quantity=1, stop_loss=z[0]*0.99, take_profit=z[0]*1.004, trade_type='sell')
            trades.append(trade)
            balance -= z[0]
            trades_made += 1
        

        for trade in trades:
            if trade.check_exit(z[0]):
                pnl = trade.profit_loss(z[0])
                balance += pnl
                trades.remove(trade)
    
    print(f"trades hanging: {len(trades)}")

    for trade in trades:
        pnl = trade.profit_loss(measurements[-1][0])
        balance += pnl

    print(f"Final Balance: ${balance:.2f}")
    print(f"trades made: {trades_made}")

    error = np.abs(np.array(measurements).flatten() - np.array(predictions))

    
    fig, ax = plt.subplots(nrows=2, ncols=1, figsize=(10, 8)) 

    ax[0].plot(measurements, label='Measurements', color='red', alpha=0.5)
    ax[0].plot(predictions, label='Predictions', color='blue', alpha=0.5)

    ax[1].plot(error, label='Prediction Error', color='green', alpha=0.5)

    fig.canvas.draw()
    plt.show()


