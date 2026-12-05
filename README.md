# TradeMind RL

TradeMind RL is an educational reinforcement learning project for studying daily trading strategies on Reliance Industries (`RELIANCE.NS`). It walks through market data collection, feature engineering, a custom Gymnasium trading environment, tabular Q-Learning, a risk-aware Double DQN agent, and historical strategy evaluation. A Streamlit dashboard provides an interactive view of the results.

> **Research and education only.** Historical performance does not guarantee future results. This project is not investment advice.

## Project at a glance

| Setting | Value |
| --- | --- |
| Market | Indian stock market |
| Instrument | Reliance Industries (`RELIANCE.NS`) |
| Data frequency | Daily |
| Starting capital | INR 100,000 |
| Actions | Hold, buy, sell |
| Transaction cost | 0.1% per transaction |

Agents use historical prices and technical indicators in a long-only market simulator. Trades execute at the next session's open, and portfolios are valued at the session close. The evaluation notebook compares learned policies with buy-and-hold, an SMA 20/50 crossover, random trading, and a cash-only baseline.

## Notebook figures

The charts below are embedded from the saved outputs of the data collection and evaluation notebooks.

### Reliance Industries: historical closing price

![Historical closing price of Reliance Industries](assets/reliance-historical-close.png)

### Daily trading volume

![Daily trading volume for Reliance Industries](assets/reliance-volume.png)

### Portfolio value by strategy

![Portfolio equity curves for the evaluated strategies](assets/strategy-equity-curves.png)

### Portfolio drawdowns

![Drawdown comparison for the evaluated strategies](assets/strategy-drawdowns.png)

## Evaluation snapshot

The following historical development results are saved in `models/evaluation_v3/` for 2024–2025. This period was inspected during development, so these figures are research comparisons rather than a fresh blind test.

| Strategy | Mean return | Mean Sharpe | Mean maximum drawdown |
| --- | ---: | ---: | ---: |
| Risk-aware DQN v3, three seeds | 5.60% | 0.41 | 8.65% |
| Risk-aware Q-Learning, three seeds | 3.00% | 0.25 | 13.38% |
| SMA 20/50 crossover | 29.09% | 0.94 | 18.40% |
| Buy-and-hold | 21.82% | 0.59 | 26.74% |
| Cash-only | 0.00% | — | 0.00% |

The notebook experiments cover:

- **Tabular Q-Learning**, which discretizes RSI, price trend, MACD momentum, daily return, and position state.
- **Risk-aware Double DQN**, with replay learning, allocation limits, risk-aware observations, holding controls, cooldowns, optional trailing exits, and drawdown and turnover penalties.
- **Reference strategies:** buy-and-hold, SMA crossover, random trading, and cash-only.

## Project structure

```text
TradeMind RL/
├── app.py
├── assets/                         # Figures exported from notebook outputs
├── data/
│   ├── raw/
│   └── processed/
├── models/
│   ├── q_learning_v3/
│   ├── dqn_v3/
│   └── evaluation_v3/
├── Notebooks/
├── src/
│   ├── trading_env.py
│   └── risk_research.py
├── requirements.txt
└── README.md
```

## Setup and dashboard

From the project root in PowerShell, create an environment and install dependencies:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Launch the dashboard:

```powershell
streamlit run app.py
```

## Run the notebooks

Run the notebooks in order:

1. `Notebooks/01_Data_Collection.ipynb` — collect and inspect historical data.
2. `Notebooks/02_Preprocessing_Features.ipynb` — create engineered features.
3. `Notebooks/03_Trading_Environment.ipynb` — validate the environment and risk controls.
4. `Notebooks/04_Tabular_Q_Learning.ipynb` — train the tabular baseline.
5. `Notebooks/05_DQN_Agent.ipynb` — train and save the risk-aware DQN v3 artifacts.
6. `Notebooks/06_Evaluation_Benchmarking.ipynb` — evaluate the agents and benchmark strategies.

Start Jupyter from the project root:

```powershell
jupyter lab
```

## Technology

Python, Pandas, NumPy, yfinance, Gymnasium, PyTorch, Matplotlib, Plotly, Streamlit, Jupyter, scikit-learn, `ta`, and Stable-Baselines3.

## Contact

**Gourab Das**  
<gourabdasju2027@gmail.com>
