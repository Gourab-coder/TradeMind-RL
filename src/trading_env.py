import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces


ACTION_HOLD, ACTION_BUY, ACTION_SELL = 0, 1, 2
ACTION_NAMES = {
    ACTION_HOLD: "HOLD",
    ACTION_BUY: "BUY",
    ACTION_SELL: "SELL",
}


def prepare_execution_prices(data):
    """Reconstruct nominal prices from split-adjusted historical OHLC data."""
    data = data.copy().sort_index()
    ratios = data["Stock Splits"].replace(0, 1).astype(float)
    factors = ratios.iloc[::-1].cumprod().iloc[::-1] / ratios

    for column in ["Open", "Close", "Dividends"]:
        data[f"Execution_{column}"] = data[column] * factors

    return data


class TradingEnvironment(gym.Env):
    """Long-only daily trading with next-open execution and close valuation."""

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        data,
        feature_columns,
        initial_capital=100_000,
        transaction_cost=0.001,
        start_idx=0,
        end_idx=None,
        render_mode=None,
        portfolio_mode="legacy",
        *,
        max_stock_allocation=1.0,
        volatility_thresholds=None,
        volatility_allocation_multipliers=(1.0, 0.75, 0.5, 0.25),
        lambda_dd=0.0,
        lambda_turnover=0.0,
        risk_aware_observation=False,
        min_holding_period=0,
        reentry_cooldown=0,
        regime_filter=False,
        trailing_stop_pct=None,
        portfolio_drawdown_limit=None,
        defensive_allocation_multiplier=0.25,
    ):
        super().__init__()

        self.data = data.copy()
        self.dates = pd.DatetimeIndex(data.index)
        self.feature_columns = list(feature_columns)
        self.initial_capital = float(initial_capital)
        self.transaction_cost = float(transaction_cost)
        self.start_idx = int(start_idx)
        self.end_idx = len(data) - 1 if end_idx is None else int(end_idx)
        self.render_mode = render_mode

        if portfolio_mode not in ("legacy", "allocation"):
            raise ValueError("Unknown portfolio mode.")
        if not (0 <= self.start_idx < self.end_idx < len(data)):
            raise ValueError("Invalid episode boundaries.")
        if not (self.initial_capital > 0 and 0 <= self.transaction_cost < 1):
            raise ValueError("Invalid capital or transaction cost.")
        if not self.dates.is_unique or not self.dates.is_monotonic_increasing:
            raise ValueError("Dates must be unique and sorted.")
        if not 0 < float(max_stock_allocation) <= 1:
            raise ValueError("max_stock_allocation must be in (0, 1].")
        if lambda_dd < 0 or lambda_turnover < 0:
            raise ValueError("Reward penalty weights must be nonnegative.")
        if min_holding_period < 0 or reentry_cooldown < 0:
            raise ValueError("Holding period and cooldown must be nonnegative.")
        if trailing_stop_pct is not None and not 0 < trailing_stop_pct < 1:
            raise ValueError("trailing_stop_pct must be between 0 and 1.")
        if portfolio_drawdown_limit is not None and not (
            0 < portfolio_drawdown_limit < 1
        ):
            raise ValueError("portfolio_drawdown_limit must be between 0 and 1.")
        if not 0 <= defensive_allocation_multiplier <= 1:
            raise ValueError("defensive_allocation_multiplier must be in [0, 1].")

        required_columns = {
            "Execution_Open",
            "Execution_Close",
            "Execution_Dividends",
            "Stock Splits",
            *self.feature_columns,
        }
        missing_columns = sorted(required_columns - set(data.columns))
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")

        self.portfolio_mode = portfolio_mode
        self.max_stock_allocation = float(max_stock_allocation)
        self.volatility_thresholds = volatility_thresholds
        self.volatility_allocation_multipliers = tuple(
            float(value) for value in volatility_allocation_multipliers
        )
        if len(self.volatility_allocation_multipliers) != 4 or any(
            not 0 <= value <= 1
            for value in self.volatility_allocation_multipliers
        ):
            raise ValueError("Expected four volatility allocation multipliers in [0, 1].")
        if volatility_thresholds is not None:
            if "Volatility_20" not in data.columns:
                raise ValueError("Volatility_20 is required for volatility sizing.")
            self.volatility_thresholds = tuple(
                float(value) for value in volatility_thresholds
            )
            if len(self.volatility_thresholds) != 3 or not all(
                np.isfinite(self.volatility_thresholds)
            ):
                raise ValueError("volatility_thresholds must contain three finite values.")
            if tuple(sorted(self.volatility_thresholds)) != self.volatility_thresholds:
                raise ValueError("volatility_thresholds must be sorted.")

        self.lambda_dd = float(lambda_dd)
        self.lambda_turnover = float(lambda_turnover)
        self.risk_aware_observation = bool(risk_aware_observation)
        self.min_holding_period = int(min_holding_period)
        self.reentry_cooldown = int(reentry_cooldown)
        self.regime_filter = bool(regime_filter)
        self.trailing_stop_pct = trailing_stop_pct
        self.portfolio_drawdown_limit = portfolio_drawdown_limit
        self.defensive_allocation_multiplier = float(
            defensive_allocation_multiplier
        )

        if self.regime_filter:
            regime_columns = {
                "EMA_20", "EMA_50", "EMA_200",
            }
            missing_regime_columns = sorted(regime_columns - set(data.columns))
            if missing_regime_columns:
                raise ValueError(
                    f"Missing regime features: {missing_regime_columns}"
                )

        self.features = data[self.feature_columns].to_numpy(np.float32)
        self.opens = data["Execution_Open"].to_numpy(dtype=np.float64)
        self.closes = data["Execution_Close"].to_numpy(dtype=np.float64)
        self.dividends = data["Execution_Dividends"].to_numpy(dtype=np.float64)
        self.splits = data["Stock Splits"].to_numpy(dtype=np.float64)

        arrays = [self.features, self.opens, self.closes, self.dividends, self.splits]
        if not all(np.isfinite(values).all() for values in arrays):
            raise ValueError("Market data and features must be finite.")
        if min(self.opens.min(), self.closes.min()) <= 0:
            raise ValueError("Execution prices must be positive.")
        if min(self.dividends.min(), self.splits.min()) < 0:
            raise ValueError("Dividends and split ratios must be nonnegative.")

        self.action_space = spaces.Discrete(3)
        extra_risk_features = 3 if self.risk_aware_observation else 0
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(len(self.feature_columns) + 3 + extra_risk_features,),
            dtype=np.float32,
        )

    def _value(self):
        return self.cash + self.shares * self.closes[self.current_idx]

    def _global_drawdown(self):
        return max(0.0, 1.0 - self._value() / self.peak_equity)

    def _risk_drawdown(self):
        return max(0.0, 1.0 - self._value() / self.risk_reference_equity)

    def _stock_fraction(self, price=None):
        value = self._value()
        if value <= 0:
            return 0.0
        mark_price = self.closes[self.current_idx] if price is None else price
        return float(self.shares * mark_price / value)

    def _volatility_multiplier(self):
        if self.volatility_thresholds is None:
            return 1.0
        volatility = float(self.data["Volatility_20"].iloc[self.current_idx])
        first, second, third = self.volatility_thresholds
        if volatility <= first:
            band = 0
        elif volatility <= second:
            band = 1
        elif volatility <= third:
            band = 2
        else:
            band = 3
        return self.volatility_allocation_multipliers[band]

    def _target_allocation(self):
        target = self.max_stock_allocation * self._volatility_multiplier()
        if (
            self.portfolio_drawdown_limit is not None
            and self._risk_drawdown() >= self.portfolio_drawdown_limit
        ):
            target *= self.defensive_allocation_multiplier
        return target

    def _regime_allows_entry(self):
        if not self.regime_filter:
            return True
        row = self.data.iloc[self.current_idx]
        return bool(
            row["EMA_20"] > row["EMA_50"]
            and row["EMA_50"] > row["EMA_200"]
        )

    def _risk_exit_reason(self):
        if self.shares <= 0:
            return None
        close = self.closes[self.current_idx]
        if (
            self.trailing_stop_pct is not None
            and self.position_high_watermark is not None
            and close <= self.position_high_watermark * (1 - self.trailing_stop_pct)
        ):
            return "trailing_stop"
        if (
            self.portfolio_drawdown_limit is not None
            and self._risk_drawdown() >= self.portfolio_drawdown_limit
        ):
            return "portfolio_drawdown"
        return None

    def _get_observation(self):
        equity = self._value()
        if self.portfolio_mode == "allocation":
            if self.risk_aware_observation:
                portfolio_features = np.array(
                    [
                        self.cash / equity,
                        self._stock_fraction(),
                        equity / self.initial_capital,
                    ],
                    dtype=np.float32,
                )
            else:
                portfolio_features = np.array(
                    [
                        self.cash / equity,
                        float(self.shares > 0),
                        self.closes[self.current_idx] / equity,
                    ],
                    dtype=np.float32,
                )
        else:
            portfolio_features = np.array(
                [
                    self.cash / self.initial_capital,
                    self.shares * self.closes[self.current_idx] / self.initial_capital,
                    equity / self.initial_capital,
                ],
                dtype=np.float32,
            )

        observation = np.concatenate(
            [self.features[self.current_idx], portfolio_features]
        )
        if self.risk_aware_observation:
            risk_features = np.array(
                [
                    self._global_drawdown(),
                    min(self.days_held / 252.0, 1.0),
                    min(self._cooldown_remaining() / max(self.reentry_cooldown, 1), 1.0),
                ],
                dtype=np.float32,
            )
            observation = np.concatenate([observation, risk_features])
        return observation.astype(np.float32, copy=False)

    def _cooldown_remaining(self):
        if self.last_exit_idx is None:
            return 0
        return max(
            0,
            self.reentry_cooldown - (self.current_idx - self.last_exit_idx),
        )

    def action_mask(self):
        """Return actions allowed using information available at the current close."""
        forced_exit = self._risk_exit_reason() is not None
        equity = self._value()
        target_allocation = self._target_allocation()
        remaining_target = max(
            0.0,
            target_allocation * equity
            - self.shares * self.closes[self.current_idx],
        )
        can_buy = (
            not forced_exit
            and self._cooldown_remaining() == 0
            and self._regime_allows_entry()
            and self.cash
            >= self.closes[self.current_idx] * (1 + self.transaction_cost)
            and remaining_target
            >= self.closes[self.current_idx]
            * (1 + target_allocation * self.transaction_cost)
        )
        can_sell = self.shares > 0 and (
            self.days_held >= self.min_holding_period or forced_exit
        )
        return np.array([True, can_buy, can_sell], dtype=bool)

    def _info(
        self,
        *,
        financial_reward=0.0,
        drawdown_increase=0.0,
        turnover=0.0,
        fee=0.0,
        dividend=0.0,
        requested_action=ACTION_HOLD,
        executed_action=ACTION_HOLD,
        forced_exit_reason=None,
    ):
        return {
            "date": self.dates[self.current_idx],
            "cash": self.cash,
            "shares": self.shares,
            "portfolio_value": self._value(),
            "portfolio_drawdown": self._global_drawdown(),
            "risk_drawdown": self._risk_drawdown(),
            "stock_fraction": self._stock_fraction(),
            "days_held": self.days_held,
            "cooldown_remaining": self._cooldown_remaining(),
            "transaction_cost": fee,
            "turnover": turnover,
            "drawdown_increase": drawdown_increase,
            "financial_reward": financial_reward,
            "total_transaction_costs": self.total_transaction_costs,
            "total_turnover": self.total_turnover,
            "total_trades": len(self.trade_log),
            "dividend_cash": dividend,
            "requested_action": requested_action,
            "executed_action": executed_action,
            "forced_exit_reason": forced_exit_reason,
        }

    def _record(self):
        self.date_history.append(self.dates[self.current_idx])
        self.portfolio_history.append(self._value())
        self.cash_history.append(self.cash)
        self.shares_history.append(self.shares)
        self.drawdown_history.append(self._global_drawdown())

        if self.shares > 0:
            close = self.closes[self.current_idx]
            self.position_high_watermark = (
                close
                if self.position_high_watermark is None
                else max(self.position_high_watermark, close)
            )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.current_idx = self.start_idx
        self.cash = self.initial_capital
        self.shares = 0
        self.days_held = 0
        self.last_exit_idx = None
        self.position_high_watermark = None
        self.peak_equity = self.initial_capital
        self.risk_reference_equity = self.initial_capital
        self.total_transaction_costs = 0.0
        self.total_turnover = 0.0
        self.trade_log = []
        self.date_history = []
        self.portfolio_history = []
        self.cash_history = []
        self.shares_history = []
        self.drawdown_history = []
        self._record()
        return self._get_observation(), self._info()

    def step(self, action):
        if self.current_idx >= self.end_idx:
            raise RuntimeError("Episode ended; reset first.")
        if not self.action_space.contains(action):
            raise ValueError("Invalid action.")

        requested_action = int(action)
        previous_equity = self._value()
        previous_drawdown = self._global_drawdown()
        current_idx = self.current_idx
        next_idx = current_idx + 1
        execution_price = self.opens[next_idx]
        forced_exit_reason = self._risk_exit_reason()
        decision_mask = self.action_mask()
        target_allocation = self._target_allocation()

        split_ratio = self.splits[next_idx] or 1.0
        previous_shares = self.shares
        entitlement = previous_shares * split_ratio
        if self.position_high_watermark is not None:
            self.position_high_watermark /= split_ratio

        self.shares = int(np.floor(entitlement + 1e-10))
        fractional_cash = max(0.0, entitlement - self.shares) * execution_price
        dividend_cash = entitlement * self.dividends[next_idx]
        self.cash += fractional_cash + dividend_cash

        executed_action = (
            ACTION_SELL
            if forced_exit_reason is not None
            else requested_action
        )
        if not decision_mask[executed_action]:
            executed_action = ACTION_HOLD

        quantity = 0
        fee = 0.0
        traded_value = 0.0
        entered_position = False
        exited_position = False

        if executed_action == ACTION_BUY:
            equity_at_execution = self.cash + self.shares * execution_price
            current_position_value = self.shares * execution_price
            remaining_target_value = max(
                0.0,
                target_allocation * equity_at_execution - current_position_value,
            )
            allocation_limited_quantity = int(
                remaining_target_value
                // (execution_price * (1 + target_allocation * self.transaction_cost))
            )
            cash_limited_quantity = int(
                self.cash // (execution_price * (1 + self.transaction_cost))
            )
            quantity = min(allocation_limited_quantity, cash_limited_quantity)

            if quantity > 0:
                entered_position = self.shares == 0
                traded_value = quantity * execution_price
                fee = traded_value * self.transaction_cost
                self.cash -= traded_value + fee
                self.shares += quantity
                if entered_position:
                    self.days_held = 0
                    self.position_high_watermark = execution_price

        elif executed_action == ACTION_SELL and self.shares > 0:
            quantity = self.shares
            traded_value = quantity * execution_price
            fee = traded_value * self.transaction_cost
            self.cash += traded_value - fee
            self.shares = 0
            self.days_held = 0
            self.last_exit_idx = next_idx
            self.position_high_watermark = None
            exited_position = True

        if quantity > 0:
            self.trade_log.append(
                {
                    "date": self.dates[next_idx],
                    "action": ACTION_NAMES[executed_action],
                    "requested_action": ACTION_NAMES[requested_action],
                    "forced_exit_reason": forced_exit_reason,
                    "shares": quantity,
                    "price": execution_price,
                    "trade_value": traded_value,
                    "transaction_cost": fee,
                    "turnover": traded_value / previous_equity,
                }
            )

        if quantity == 0:
            executed_action = ACTION_HOLD

        self.total_transaction_costs += fee
        turnover = traded_value / previous_equity if quantity else 0.0
        self.total_turnover += turnover
        if self.cash < -1e-8:
            raise RuntimeError("Negative cash balance.")
        self.cash = max(0.0, self.cash)

        self.current_idx = next_idx
        if self.shares > 0 and not entered_position:
            self.days_held += 1
        self.peak_equity = max(self.peak_equity, self._value())
        current_drawdown = self._global_drawdown()
        drawdown_increase = max(0.0, current_drawdown - previous_drawdown)
        financial_reward = float(np.log(self._value() / previous_equity))
        reward = float(
            financial_reward
            - self.lambda_dd * drawdown_increase
            - self.lambda_turnover * turnover
        )

        if forced_exit_reason is not None and exited_position:
            self.risk_reference_equity = self._value()
        else:
            self.risk_reference_equity = max(
                self.risk_reference_equity,
                self._value(),
            )

        self._record()
        terminated = next_idx == self.end_idx
        info = self._info(
            financial_reward=financial_reward,
            drawdown_increase=drawdown_increase,
            turnover=turnover,
            fee=fee,
            dividend=dividend_cash,
            requested_action=requested_action,
            executed_action=executed_action,
            forced_exit_reason=forced_exit_reason,
        )
        info["fractional_cash"] = fractional_cash

        return self._get_observation(), reward, terminated, False, info

    def render(self):
        print(self._info())
