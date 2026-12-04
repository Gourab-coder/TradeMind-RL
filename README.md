# TradeMind RL

An educational reinforcement learning project for researching daily stock trading strategies on historical Reliance Industries data (`RELIANCE.NS`). It brings together market data collection, technical feature engineering, a custom trading environment, Q-Learning and Double DQN agents, historical evaluation, and an interactive Streamlit dashboard.

> This project is for research and education. Historical results do not guarantee future performance and are not investment advice.

## Project overview

| Setting | Value |
| --- | --- |
| Market | Indian stock market |
| Instrument | Reliance Industries (`RELIANCE.NS`) |
| Data frequency | Daily |
| Starting capital | INR 100,000 |
| Actions | Hold, buy, sell |
| Transaction cost | 0.1% per transaction |

The agents act in a simulated market using historical prices and engineered technical features. Trades execute at the next session’s open, and portfolios are valued at the session close. The evaluation compares learned policies with buy-and-hold, random trading, and a cash-only baseline.

## Strategy results

These are the saved historical test results for 2024–2025. The test period was inspected during development, so treat the figures as a project demonstration rather than a fresh blind evaluation.

| Strategy | Total return | Sharpe ratio | Maximum drawdown | Transactions |
| --- | ---: | ---: | ---: | ---: |
| Tabular Q-Learning | 4.68% | 0.62 | 2.23% | 10 |
| Double DQN | 21.23% | 0.65 | 20.44% | 98 |
| Buy-and-Hold | 21.82% | 0.59 | 26.74% | 1 |
| Random Trading | -12.54% | -0.37 | 34.06% | 161 |
| Cash-Only | 0.00% | — | 0.00% | 0 |

## Visualizations

The figures below are exported from the saved outputs of the project notebooks.

### Historical Reliance closing price

![Reliance Industries historical closing price from 2015 to 2025](assets/reliance-historical-close.png)

### Test-period portfolio comparison

![Portfolio value comparison for the evaluated strategies](assets/strategy-equity-curves.png)

### Portfolio drawdown comparison

![Drawdown comparison for the evaluated strategies](assets/strategy-drawdowns.png)

### Q-Learning training rewards

![Q-Learning episode rewards and 10-episode moving average](assets/q-learning-training-rewards.png)

## Strategies

- **Tabular Q-Learning** discretizes RSI, price trend, MACD momentum, daily return, and position state, then learns action values in a Q-table.
- **Double DQN** uses a neural network and replay buffer to learn from market and portfolio observations. Multiple seeds are trained, with a checkpoint selected using validation results.
- **Buy-and-Hold** buys at the start of the evaluation period and holds the position.
- **Random Trading** selects actions randomly as a reference baseline.
- **Cash-Only** holds cash throughout the period.

## Technology stack

- **Python** for project logic and analysis
- **Pandas** and **NumPy** for data processing
- **yfinance** for historical market data collection
- **Gymnasium** for the custom trading environment
- **PyTorch** for the Double DQN agent
- **Matplotlib** and **Plotly** for charts
- **Streamlit** for the interactive dashboard
- **Jupyter** for the project notebooks
- **scikit-learn**, **ta**, and **Stable-Baselines3** for the broader ML and indicator toolkit

## Project structure

```text
TradeMind RL/
├── app.py                         # Streamlit dashboard
├── assets/                        # Notebook figures used in this README
├── data/
│   ├── raw/                       # Downloaded historical market data
│   └── processed/                 # Feature-engineered market data
├── models/
│   ├── q_learning/                # Q-table, configuration, training history
│   ├── dqn_v2/                    # DQN weights, configuration, training history
│   └── evaluation_v2/             # Metrics, equity curves, trades, and actions
├── Notebooks/                    # Data, environment, training, and evaluation
├── src/                           # Reusable trading environment
├── requirements.txt
└── README.md
```

## Run the Streamlit dashboard

Open PowerShell in the project root and create an environment, install the dependencies, then launch the app:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

If the virtual environment is already set up, launch without activating it:

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

Streamlit prints a local URL in the terminal. Open that URL in your browser. The dashboard reads the processed dataset and evaluation artifacts from `data/` and `models/`.

## Run the notebooks

The notebooks document the workflow from raw market data to evaluation:

1. `Notebooks/01_Data_Collection.ipynb` — collect and inspect historical data.
2. `Notebooks/02_Preprocessing_Features.ipynb` — clean the data and create technical features.
3. `Notebooks/03_Trading_Environment.ipynb` — inspect and validate the market simulator.
4. `Notebooks/04_Tabular_Q_Learning.ipynb` — train and evaluate the Q-Learning agent.
5. `Notebooks/05_DQN_Agent.ipynb` — train the Double DQN agent.
6. `Notebooks/06_Evaluation_Benchmarking.ipynb` — compare strategies and save evaluation artifacts.

Start Jupyter from the project root:

```powershell
jupyter lab
```

## Contact

**Gourab Das**  
<gourabdasju2027@gmail.com>
