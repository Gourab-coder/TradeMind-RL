import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "processed" / "RELIANCE_NS_FEATURES.csv"
MODEL_DIR = ROOT / "models"
Q_LEARNING_DIR = MODEL_DIR / "q_learning"


def find_artifact_dir(candidates, required_files):
    """Choose the newest available artifact directory with all required files."""
    for candidate in candidates:
        if all((candidate / filename).is_file() for filename in required_files):
            return candidate
    return candidates[0]


EVALUATION_DIR = find_artifact_dir(
    [MODEL_DIR / name for name in ("evaluation_v3", "evaluation", "evaluation_v2")],
    ("performance_metrics.csv", "equity_curves.csv", "drawdown_curves.csv"),
)
DQN_DIR = find_artifact_dir(
    [MODEL_DIR / name for name in ("dqn_v3", "dqn", "dqn_v2")],
    ("config.json",),
)

STRATEGY_FILES = {
    "Tabular Q-Learning": "q_learning",
    "Original DQN v2": "dqn_v2",
    "Risk-managed DQN v3": "dqn_v3",
    "DQN": "dqn",
    "Buy-and-Hold": "buy_and_hold",
    "Random Trading": "random_trading",
    "Cash-Only": "cash_only",
}
STRATEGY_COLORS = {
    "Tabular Q-Learning": "#a78bfa",
    "Original DQN v2": "#64748b",
    "Risk-managed DQN v3": "#34d399",
    "DQN": "#38bdf8",
    "Buy-and-Hold": "#34d399",
    "Random Trading": "#fbbf24",
    "Cash-Only": "#94a3b8",
}

st.set_page_config(
    page_title="TradeMind RL | Research Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 3rem;}
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, rgba(30, 41, 59, .78), rgba(15, 23, 42, .72));
        border: 1px solid rgba(148, 163, 184, .18);
        padding: 1rem 1.15rem;
        border-radius: 14px;
    }
    [data-testid="stMetricLabel"] {color: #94a3b8;}
    .hero-kicker {
        color: #38bdf8;
        font-size: .78rem;
        font-weight: 700;
        letter-spacing: .16em;
        text-transform: uppercase;
        margin-bottom: .35rem;
    }
    .hero-title {font-size: 2.4rem; font-weight: 750; margin: 0;}
    .hero-copy {color: #94a3b8; margin-top: .45rem; max-width: 850px;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def read_csv(path_string, date_columns=()):
    path = Path(path_string)
    if not path.is_file():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    for column in date_columns:
        if column in frame.columns:
            frame[column] = pd.to_datetime(frame[column], errors="coerce")
    return frame


@st.cache_data(show_spinner=False)
def read_json(path_string):
    path = Path(path_string)
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def money(value, currency="INR"):
    if pd.isna(value):
        return "—"
    return f"{currency} {value:,.0f}"


def percentage(value, decimals=1):
    if pd.isna(value):
        return "—"
    return f"{value:,.{decimals}f}%"


def short_number(value):
    if pd.isna(value):
        return "—"
    return f"{value:,.2f}"


def format_metric_table(frame):
    visible = [
        "Initial_Capital",
        "Final_Portfolio_Value",
        "Net_Profit",
        "Total_Return_Pct",
        "CAGR_Pct",
        "Sharpe_Ratio",
        "Sortino_Ratio",
        "Max_Drawdown_Pct",
        "Market_Exposure_Pct",
        "Total_Trades",
        "Completed_Trades",
        "Win_Rate_Pct",
        "Profit_Factor",
        "Average_Holding_Days",
    ]
    columns = [column for column in visible if column in frame.columns]
    return frame[columns].rename(
        columns={
            "Initial_Capital": "Starting capital",
            "Final_Portfolio_Value": "Final value",
            "Net_Profit": "Net profit",
            "Total_Return_Pct": "Total return (%)",
            "CAGR_Pct": "CAGR (%)",
            "Sharpe_Ratio": "Sharpe",
            "Sortino_Ratio": "Sortino",
            "Max_Drawdown_Pct": "Max drawdown (%)",
            "Market_Exposure_Pct": "Market exposure (%)",
            "Total_Trades": "Transactions",
            "Completed_Trades": "Completed positions",
            "Win_Rate_Pct": "Win rate (%)",
            "Profit_Factor": "Profit factor",
            "Average_Holding_Days": "Avg. holding days",
        }
    )


def show_missing_data():
    missing = []
    required_files = [
        EVALUATION_DIR / "performance_metrics.csv",
        EVALUATION_DIR / "equity_curves.csv",
        EVALUATION_DIR / "drawdown_curves.csv",
    ]
    missing.extend(path for path in required_files if not path.is_file())
    if missing:
        st.error(
            "Evaluation outputs are missing. Run the evaluation notebook first, "
            "then refresh this page."
        )
        st.code("\n".join(str(path.relative_to(ROOT)) for path in missing))
        st.stop()


show_missing_data()

metrics = read_csv(EVALUATION_DIR / "performance_metrics.csv")
equity = read_csv(EVALUATION_DIR / "equity_curves.csv", ("Date",))
drawdown = read_csv(EVALUATION_DIR / "drawdown_curves.csv", ("Date",))
evaluation_config = read_json(EVALUATION_DIR / "evaluation_config.json")
market = read_csv(DATA_FILE, ("Date",))
q_config = read_json(Q_LEARNING_DIR / "config.json")
dqn_config = read_json(DQN_DIR / "config.json")
environment_config = read_json(MODEL_DIR / "trading_environment_config.json")

if "Strategy" in metrics.columns:
    metrics = metrics.set_index("Strategy")

available_strategies = [
    strategy for strategy in STRATEGY_FILES if strategy in equity.columns
]
if not available_strategies:
    st.error("No strategy equity curves were found in the evaluation outputs.")
    st.stop()

date_min = equity["Date"].min().date()
date_max = equity["Date"].max().date()

with st.sidebar:
    st.markdown("## TradeMind RL")
    st.caption("Reinforcement learning research dashboard")
    page = st.radio(
        "Explore",
        [
            "Overview",
            "Strategy comparison",
            "Portfolio & risk",
            "Trades & decisions",
            "Training lab",
            "Market explorer",
            "Model details",
        ],
        label_visibility="collapsed",
    )
    st.divider()
    selected_strategies = st.multiselect(
        "Strategies",
        available_strategies,
        default=available_strategies,
        help="Choose the strategies shown in comparison charts.",
    )
    selected_strategies = selected_strategies or available_strategies
    date_range = st.date_input(
        "Evaluation period",
        value=(date_min, date_max),
        min_value=date_min,
        max_value=date_max,
    )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range
    else:
        start_date, end_date = date_min, date_max
    st.divider()
    st.caption("RELIANCE.NS · Daily bars · INR")

filtered_equity = equity.loc[
    equity["Date"].dt.date.between(start_date, end_date)
].copy()
filtered_drawdown = drawdown.loc[
    drawdown["Date"].dt.date.between(start_date, end_date)
].copy()


def equity_figure(frame, strategies):
    figure = go.Figure()
    for strategy in strategies:
        if strategy not in frame.columns:
            continue
        figure.add_trace(
            go.Scatter(
                x=frame["Date"],
                y=frame[strategy],
                name=strategy,
                mode="lines",
                line={"width": 2.5, "color": STRATEGY_COLORS.get(strategy)},
                hovertemplate="%{x|%d %b %Y}<br>INR %{y:,.0f}<extra>%{fullData.name}</extra>",
            )
        )
    figure.update_layout(
        template="plotly_dark",
        height=430,
        margin={"l": 10, "r": 10, "t": 20, "b": 10},
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.08, "x": 0},
        yaxis_title="Portfolio value (INR)",
        xaxis_title=None,
    )
    return figure


def drawdown_figure(frame, strategies):
    figure = go.Figure()
    for strategy in strategies:
        if strategy not in frame.columns:
            continue
        figure.add_trace(
            go.Scatter(
                x=frame["Date"],
                y=frame[strategy] * 100,
                name=strategy,
                mode="lines",
                line={"width": 1.8, "color": STRATEGY_COLORS.get(strategy)},
                fill="tozeroy",
                hovertemplate="%{x|%d %b %Y}<br>%{y:.2f}%<extra>%{fullData.name}</extra>",
            )
        )
    figure.update_layout(
        template="plotly_dark",
        height=340,
        margin={"l": 10, "r": 10, "t": 20, "b": 10},
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.12, "x": 0},
        yaxis_title="Drawdown (%)",
        xaxis_title=None,
    )
    return figure


def render_header(title, description):
    st.markdown(
        f'<div class="hero-kicker">TradeMind RL / Research</div>'
        f'<h1 class="hero-title">{title}</h1>'
        f'<p class="hero-copy">{description}</p>',
        unsafe_allow_html=True,
    )


if page == "Overview":
    render_header(
        "Learning to trade, made visible.",
        "An interactive view of the project’s Q-Learning and Double DQN agents, "
        "their historical benchmarks, and the market features behind each decision.",
    )

    dqn_name = (
        "Risk-managed DQN v3"
        if "Risk-managed DQN v3" in metrics.index
        else "DQN"
    )
    dqn_row = metrics.loc[dqn_name] if dqn_name in metrics.index else pd.Series(dtype=float)
    benchmark_row = (
        metrics.loc["Buy-and-Hold"]
        if "Buy-and-Hold" in metrics.index
        else pd.Series(dtype=float)
    )
    return_value = dqn_row.get("Total_Return_Pct", np.nan)
    benchmark_return = benchmark_row.get("Total_Return_Pct", np.nan)
    return_gap = return_value - benchmark_return
    best_strategy = (
        metrics["Total_Return_Pct"].idxmax()
        if "Total_Return_Pct" in metrics.columns
        else "—"
    )
    total_days = int(len(filtered_equity))

    cards = st.columns(4)
    cards[0].metric("Strategies", len(available_strategies))
    cards[1].metric("Evaluation sessions", total_days)
    cards[2].metric(
        f"{dqn_name} return",
        percentage(return_value),
        f"{return_gap:+.1f} pts vs. buy-and-hold",
    )
    cards[3].metric("Highest historical return", best_strategy)

    left, right = st.columns([1.65, 1])
    with left:
        st.subheader("Portfolio growth")
        st.plotly_chart(
            equity_figure(filtered_equity, selected_strategies),
            use_container_width=True,
        )
    with right:
        st.subheader("At a glance")
        if "Total_Return_Pct" in metrics:
            ranked = metrics["Total_Return_Pct"].sort_values(ascending=False)
            rank_figure = px.bar(
                x=ranked.values,
                y=ranked.index,
                orientation="h",
                labels={"x": "Total return (%)", "y": "Strategy"},
                color=ranked.index,
                color_discrete_map=STRATEGY_COLORS,
            )
            rank_figure.update_layout(
                template="plotly_dark",
                height=430,
                showlegend=False,
                margin={"l": 10, "r": 10, "t": 20, "b": 10},
            )
            st.plotly_chart(rank_figure, use_container_width=True)

    st.subheader("Performance snapshot")
    st.dataframe(format_metric_table(metrics), use_container_width=True)
    if not evaluation_config.get("fresh_blind_test", True):
        st.info(
            "This comparison uses a historical test period that was inspected "
            "during development. Treat it as research context, not a prospective result."
        )

elif page == "Strategy comparison":
    render_header(
        "Strategy comparison",
        "Compare return, drawdown, risk-adjusted performance, trading activity, and exposure.",
    )
    comparison = metrics.loc[
        metrics.index.intersection(selected_strategies)
    ].copy()
    if "Total_Return_Pct" in comparison:
        comparison = comparison.sort_values("Total_Return_Pct", ascending=False)
    st.dataframe(format_metric_table(comparison), use_container_width=True)

    metric_choices = {
        "Total return (%)": "Total_Return_Pct",
        "CAGR (%)": "CAGR_Pct",
        "Sharpe ratio": "Sharpe_Ratio",
        "Maximum drawdown (%)": "Max_Drawdown_Pct",
        "Win rate (%)": "Win_Rate_Pct",
        "Market exposure (%)": "Market_Exposure_Pct",
    }
    existing_choices = {
        label: column
        for label, column in metric_choices.items()
        if column in comparison.columns
    }
    if existing_choices:
        selected_metric_label = st.selectbox(
            "Metric to chart", list(existing_choices)
        )
        metric_column = existing_choices[selected_metric_label]
        metric_figure = px.bar(
            comparison.reset_index(),
            x="Strategy",
            y=metric_column,
            color="Strategy",
            color_discrete_map=STRATEGY_COLORS,
            labels={metric_column: selected_metric_label},
            text_auto=".2f",
        )
        metric_figure.update_layout(
            template="plotly_dark",
            height=380,
            showlegend=False,
            margin={"l": 10, "r": 10, "t": 25, "b": 10},
        )
        st.plotly_chart(metric_figure, use_container_width=True)

    st.subheader("Equity curves")
    st.plotly_chart(
        equity_figure(filtered_equity, selected_strategies),
        use_container_width=True,
    )

elif page == "Portfolio & risk":
    render_header(
        "Portfolio & risk",
        "See how capital evolved and how deep each strategy’s peak-to-trough declines became.",
    )
    chosen = st.selectbox("Focus strategy", selected_strategies)
    row = metrics.loc[chosen] if chosen in metrics.index else pd.Series(dtype=float)
    value_col, return_col, drawdown_col, exposure_col = st.columns(4)
    value_col.metric("Ending portfolio", money(row.get("Final_Portfolio_Value", np.nan)))
    return_col.metric("Total return", percentage(row.get("Total_Return_Pct", np.nan)))
    drawdown_col.metric("Maximum drawdown", percentage(row.get("Max_Drawdown_Pct", np.nan)))
    exposure_col.metric("Market exposure", percentage(row.get("Market_Exposure_Pct", np.nan)))

    st.subheader("Portfolio value")
    st.plotly_chart(
        equity_figure(filtered_equity, [chosen]), use_container_width=True
    )
    st.subheader("Drawdown from prior peak")
    st.plotly_chart(
        drawdown_figure(filtered_drawdown, [chosen]), use_container_width=True
    )

    portfolio_path = EVALUATION_DIR / "portfolios" / f"{STRATEGY_FILES[chosen]}.csv"
    portfolio = read_csv(portfolio_path, ("Date",))
    if not portfolio.empty and {"Date", "Cash", "Shares"}.issubset(portfolio.columns):
        latest = portfolio.iloc[-1]
        cash_col, shares_col, invested_col = st.columns(3)
        cash_col.metric("Ending cash", money(latest["Cash"]))
        shares_col.metric("Shares held", f"{latest['Shares']:,.0f}")
        if "Portfolio_Value" in portfolio:
            invested_col.metric(
                "Ending invested value",
                money(latest["Portfolio_Value"] - latest["Cash"]),
            )

elif page == "Trades & decisions":
    render_header(
        "Trades & decisions",
        "Inspect the agent’s actions, executed transactions, and completed positions.",
    )
    chosen = st.selectbox("Strategy activity", available_strategies)
    file_stem = STRATEGY_FILES[chosen]
    actions = read_csv(
        EVALUATION_DIR / "actions" / f"{file_stem}.csv",
        ("Decision_Date", "Execution_Date"),
    )
    trades = read_csv(
        EVALUATION_DIR / "trades" / f"{file_stem}.csv", ("date",)
    )
    completed = read_csv(
        EVALUATION_DIR / "completed_trades" / f"{file_stem}.csv",
        ("Entry_Date", "Exit_Date"),
    )

    if not actions.empty and "Action_Name" in actions:
        action_counts = (
            actions["Action_Name"]
            .value_counts()
            .reindex(["BUY", "SELL", "HOLD"], fill_value=0)
        )
        action_columns = st.columns(3)
        for column, action_name in zip(action_columns, action_counts.index):
            column.metric(f"{action_name} decisions", int(action_counts[action_name]))
        action_chart = px.bar(
            x=action_counts.index,
            y=action_counts.values,
            color=action_counts.index,
            color_discrete_map={"BUY": "#34d399", "SELL": "#fb7185", "HOLD": "#94a3b8"},
            labels={"x": "Action", "y": "Decisions"},
        )
        action_chart.update_layout(
            template="plotly_dark",
            height=300,
            showlegend=False,
            margin={"l": 10, "r": 10, "t": 20, "b": 10},
        )
        st.plotly_chart(action_chart, use_container_width=True)

    activity_tabs = st.tabs(["Decisions", "Transactions", "Completed positions"])
    with activity_tabs[0]:
        if actions.empty:
            st.info("No action history is available for this strategy.")
        else:
            st.dataframe(actions.sort_values("Execution_Date", ascending=False), use_container_width=True)
    with activity_tabs[1]:
        if trades.empty:
            st.info("No executed transactions are available for this strategy.")
        else:
            st.dataframe(trades.sort_values("date", ascending=False), use_container_width=True)
    with activity_tabs[2]:
        if completed.empty:
            st.info("No completed position records are available for this strategy.")
        else:
            st.dataframe(
                completed.sort_values("Entry_Date", ascending=False),
                use_container_width=True,
            )

elif page == "Training lab":
    render_header(
        "Training lab",
        "Explore episode-level learning behavior and the learned tabular policy.",
    )
    training_tabs = st.tabs(["Q-Learning", "Double DQN", "Learned Q-table"])
    q_history = read_csv(Q_LEARNING_DIR / "training_history.csv")
    dqn_history = read_csv(DQN_DIR / "training_history.csv")

    with training_tabs[0]:
        if q_history.empty:
            st.info("Q-Learning training history was not found.")
        else:
            q_metric = st.selectbox(
                "Q-Learning episode metric",
                [column for column in ["Return_Pct", "Reward", "Epsilon", "Mean_TD_Error", "Trades"] if column in q_history],
                key="q_learning_metric",
            )
            q_figure = px.line(
                q_history,
                x="Episode",
                y=q_metric,
                labels={q_metric: q_metric.replace("_", " ")},
            )
            q_figure.update_layout(template="plotly_dark", height=390)
            st.plotly_chart(q_figure, use_container_width=True)
            if {"Episode", "Return_Pct"}.issubset(q_history.columns):
                q_return = px.line(
                    q_history,
                    x="Episode",
                    y="Return_Pct",
                    labels={"Return_Pct": "Episode return (%)"},
                )
                q_return.update_layout(template="plotly_dark", height=320)
                st.plotly_chart(q_return, use_container_width=True)
            st.dataframe(q_history, use_container_width=True)

    with training_tabs[1]:
        if dqn_history.empty:
            st.info("Double DQN training history was not found.")
        else:
            dqn_metric = st.selectbox(
                "Double DQN episode metric",
                [column for column in ["Return_Pct", "Epsilon", "Loss", "Validation_Return_Pct"] if column in dqn_history],
                key="dqn_metric",
            )
            dqn_figure = px.line(
                dqn_history,
                x="Episode",
                y=dqn_metric,
                color="Seed" if "Seed" in dqn_history else None,
                labels={dqn_metric: dqn_metric.replace("_", " ")},
            )
            dqn_figure.update_layout(template="plotly_dark", height=410)
            st.plotly_chart(dqn_figure, use_container_width=True)
            seed_summary = read_csv(DQN_DIR / "seed_summary.csv")
            if not seed_summary.empty:
                st.caption(f"Validation-selected seed: {dqn_config.get('best_seed', '—')}")
                st.dataframe(seed_summary, use_container_width=True)

    with training_tabs[2]:
        q_table = read_csv(Q_LEARNING_DIR / "q_table.csv")
        if q_table.empty:
            st.info("The saved Q-table was not found.")
        else:
            state_column = q_table.columns[0]
            q_values = q_table.set_index(state_column)
            st.caption("Each row is an encoded market and portfolio state; each column is an action value.")
            st.dataframe(q_values.style.format("{:.3f}").background_gradient(cmap="PuBu"), use_container_width=True)

elif page == "Market explorer":
    render_header(
        "Market explorer",
        "Browse the processed Reliance price history and engineered technical features.",
    )
    if market.empty:
        st.warning("Processed market data was not found. Run the preprocessing notebook first.")
    else:
        market_min = market["Date"].min().date()
        market_max = market["Date"].max().date()
        market_range = st.date_input(
            "Market date range",
            value=(market_min, market_max),
            min_value=market_min,
            max_value=market_max,
            key="market_date_range",
        )
        if isinstance(market_range, tuple) and len(market_range) == 2:
            market_start, market_end = market_range
        else:
            market_start, market_end = market_min, market_max
        market_view = market.loc[
            market["Date"].dt.date.between(market_start, market_end)
        ].copy()

        if market_view.empty:
            st.info("No market observations fall inside this date range.")
        else:
            latest = market_view.iloc[-1]
            price_col, rsi_col, volatility_col = st.columns(3)
            price_col.metric("Latest close", money(latest["Close"]))
            rsi_col.metric("RSI (14)", short_number(latest.get("RSI_14", np.nan)))
            volatility_col.metric(
                "Annualized volatility",
                percentage(latest.get("Annualized_Volatility_20", np.nan) * 100),
            )

            price_figure = go.Figure(
                data=[
                    go.Candlestick(
                        x=market_view["Date"],
                        open=market_view["Open"],
                        high=market_view["High"],
                        low=market_view["Low"],
                        close=market_view["Close"],
                        name="RELIANCE.NS",
                    )
                ]
            )
            for column, label, color in [
                ("SMA_20", "SMA 20", "#fbbf24"),
                ("SMA_50", "SMA 50", "#a78bfa"),
            ]:
                if column in market_view:
                    price_figure.add_trace(
                        go.Scatter(
                            x=market_view["Date"],
                            y=market_view[column],
                            mode="lines",
                            name=label,
                            line={"color": color, "width": 1.5},
                        )
                    )
            price_figure.update_layout(
                template="plotly_dark",
                height=470,
                xaxis_rangeslider_visible=False,
                hovermode="x unified",
                margin={"l": 10, "r": 10, "t": 20, "b": 10},
            )
            st.plotly_chart(price_figure, use_container_width=True)

            feature_options = [
                column
                for column in [
                    "RSI_14",
                    "MACD",
                    "MACD_Histogram",
                    "BB_Width",
                    "Volatility_20",
                    "Relative_Volume",
                    "Daily_Return",
                ]
                if column in market_view.columns
            ]
            if feature_options:
                feature = st.selectbox("Technical feature", feature_options)
                feature_figure = px.line(
                    market_view,
                    x="Date",
                    y=feature,
                    labels={feature: feature.replace("_", " ")},
                )
                feature_figure.update_layout(template="plotly_dark", height=300)
                st.plotly_chart(feature_figure, use_container_width=True)
            st.dataframe(market_view.sort_values("Date", ascending=False), use_container_width=True)

elif page == "Model details":
    render_header(
        "Model details",
        "Inspect the experiment setup, agent configurations, and market simulation assumptions.",
    )
    if evaluation_config.get("limitations"):
        st.info("Evaluation assumptions: " + " · ".join(evaluation_config["limitations"]))

    overview_columns = st.columns(4)
    overview_columns[0].metric("Ticker", dqn_config.get("ticker", "RELIANCE.NS"))
    overview_columns[1].metric("Starting capital", money(dqn_config.get("initial_capital", 0)))
    overview_columns[2].metric(
        "Transaction cost",
        percentage(dqn_config.get("transaction_cost", 0) * 100, 2),
    )
    overview_columns[3].metric("DQN seeds", len(dqn_config.get("seeds", [])))

    detail_tabs = st.tabs(["Experiment", "Q-Learning", "Double DQN", "Environment"])
    with detail_tabs[0]:
        st.subheader("Chronological data splits")
        split_rows = [
            {"Split": "Training", "Start": q_config.get("train_start"), "End": q_config.get("train_end")},
            {"Split": "Validation", "Start": q_config.get("validation_start"), "End": q_config.get("validation_end")},
            {"Split": "Test", "Start": q_config.get("test_start"), "End": q_config.get("test_end")},
        ]
        st.dataframe(pd.DataFrame(split_rows), hide_index=True, use_container_width=True)
        st.json(evaluation_config)
    with detail_tabs[1]:
        st.subheader(q_config.get("algorithm", "Tabular Q-Learning"))
        st.json(q_config)
    with detail_tabs[2]:
        st.subheader(dqn_config.get("algorithm", "Double DQN"))
        st.json(dqn_config)
    with detail_tabs[3]:
        st.subheader("Trading simulation")
        st.json(environment_config)

st.divider()
st.caption(
    "TradeMind RL is an educational research project. Historical backtests are "
    "sensitive to the data and assumptions shown above and are not investment advice."
)
