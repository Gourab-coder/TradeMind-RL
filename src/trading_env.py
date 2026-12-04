import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces

ACTION_HOLD, ACTION_BUY, ACTION_SELL = 0, 1, 2
ACTION_NAMES = {0: 'HOLD', 1: 'BUY', 2: 'SELL'}

def prepare_execution_prices(data):
    data = data.copy().sort_index()
    ratios = data['Stock Splits'].replace(0, 1).astype(float)
    factors = ratios.iloc[::-1].cumprod().iloc[::-1] / ratios
    for col in ['Open', 'Close', 'Dividends']:
        data['Execution_' + col] = data[col] * factors
    return data

class TradingEnvironment(gym.Env):
    metadata = {'render_modes': ['human']}

    def __init__(self, data, feature_columns, initial_capital=100_000,
                 transaction_cost=0.001, start_idx=0, end_idx=None,
                 render_mode=None, portfolio_mode="legacy"):
        super().__init__()
        self.data = data.copy()
        self.dates = pd.DatetimeIndex(data.index)
        self.feature_columns = list(feature_columns)
        self.initial_capital = float(initial_capital)
        self.transaction_cost = float(transaction_cost)
        self.start_idx = int(start_idx)
        self.end_idx = len(data)-1 if end_idx is None else int(end_idx)
        self.render_mode = render_mode
        if portfolio_mode not in ("legacy", "allocation"):
            raise ValueError("Unknown portfolio mode")
        self.portfolio_mode = portfolio_mode
        if not (0 <= self.start_idx < self.end_idx < len(data)):
            raise ValueError('Invalid episode boundaries')
        if not (self.initial_capital > 0 and 0 <= self.transaction_cost < 1):
            raise ValueError('Invalid capital or fee')
        if not self.dates.is_unique or not self.dates.is_monotonic_increasing:
            raise ValueError('Dates must be unique and sorted')
        self.features = data[self.feature_columns].to_numpy(np.float32)
        self.opens = data['Execution_Open'].to_numpy(float)
        self.closes = data['Execution_Close'].to_numpy(float)
        self.dividends = data['Execution_Dividends'].to_numpy(float)
        self.splits = data['Stock Splits'].to_numpy(float)
        if not all(np.isfinite(x).all() for x in [self.features,self.opens,self.closes,self.dividends,self.splits]):
            raise ValueError('Nonfinite data')
        if min(self.opens.min(),self.closes.min()) <= 0 or min(self.dividends.min(),self.splits.min()) < 0:
            raise ValueError('Invalid market data')
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(-np.inf,np.inf,shape=(len(self.feature_columns)+3,),dtype=np.float32)

    def _value(self):
        return self.cash + self.shares * self.closes[self.current_idx]

    def _get_observation(self):
        equity = self._value()
        if self.portfolio_mode == "allocation":
            allocation = np.array([self.cash / equity, float(self.shares > 0),
                                   self.closes[self.current_idx] / equity], dtype=np.float32)
            return np.concatenate([self.features[self.current_idx], allocation])
        return np.concatenate([self.features[self.current_idx], np.array([
            self.cash/self.initial_capital,
            self.shares*self.closes[self.current_idx]/self.initial_capital,
            equity/self.initial_capital], dtype=np.float32)])

    def action_mask(self):
        # Only use information available at the current close.
        # BUY can still fail if the next opening price gaps upward.
        return np.array([True, self.cash >= self.closes[self.current_idx] *
                         (1 + self.transaction_cost), self.shares > 0], dtype=bool)

    def _info(self, fee=0., dividend=0.):
        return dict(date=self.dates[self.current_idx], cash=self.cash, shares=self.shares,
                    portfolio_value=self._value(), transaction_cost=fee,
                    total_transaction_costs=self.total_transaction_costs,
                    total_trades=len(self.trade_log), dividend_cash=dividend)

    def _record(self):
        self.date_history.append(self.dates[self.current_idx])
        self.portfolio_history.append(self._value())
        self.cash_history.append(self.cash)
        self.shares_history.append(self.shares)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.current_idx = self.start_idx
        self.cash = self.initial_capital
        self.shares = 0
        self.total_transaction_costs = 0.
        self.trade_log = []
        self.date_history, self.portfolio_history = [], []
        self.cash_history, self.shares_history = [], []
        self._record()
        return self._get_observation(), self._info()

    def step(self, action):
        if self.current_idx >= self.end_idx:
            raise RuntimeError('Episode ended; reset first')
        if not self.action_space.contains(action):
            raise ValueError('Invalid action')
        previous = self._value()
        i = self.current_idx + 1
        price = self.opens[i]
        ratio = self.splits[i] or 1.
        entitlement = self.shares * ratio
        # Fractional split entitlement settled at opening price (simplification).
        self.shares = int(np.floor(entitlement + 1e-10))
        self.cash += max(0., entitlement-self.shares)*price
        dividend = entitlement*self.dividends[i]
        self.cash += dividend
        quantity = 0
        fee = 0.
        if action == ACTION_BUY:
            quantity = int(self.cash // (price*(1+self.transaction_cost)))
            if quantity:
                fee = quantity*price*self.transaction_cost
                self.cash -= quantity*price+fee
                self.shares += quantity
        elif action == ACTION_SELL and self.shares:
            quantity = self.shares
            fee = quantity*price*self.transaction_cost
            self.cash += quantity*price-fee
            self.shares = 0
        if quantity:
            self.trade_log.append(dict(date=self.dates[i], action=ACTION_NAMES[action], shares=quantity, price=price, transaction_cost=fee))
        self.total_transaction_costs += fee
        if self.cash < -1e-8:
            raise RuntimeError('Negative cash')
        self.cash = max(0.,self.cash)
        self.current_idx = i
        self._record()
        reward = float(np.log(self._value()/previous))
        return self._get_observation(), reward, i == self.end_idx, False, self._info(fee,dividend)

    def render(self):
        print(self._info())
