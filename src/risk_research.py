import json
import random
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from src.trading_env import TradingEnvironment, prepare_execution_prices

CAPITAL, FEE = 100_000, 0.001
FEATURES = ['Daily_Return', 'RSI_14', 'Volatility_20', 'Relative_Volume',
            'SMA_20_Distance', 'SMA_50_Distance', 'MACD_Histogram_Relative',
            'EMA_20_Distance', 'EMA_50_Distance', 'EMA_200_Distance',
            'EMA_20_50', 'EMA_50_200', 'EMA_20_Slope']
RULES = {'Buy-and-Hold': None, 'SMA 20/50 crossover': ('SMA_20','SMA_50'),
         'EMA 20/50 crossover': ('EMA_20','EMA_50'),
         'EMA 50/200 crossover': ('EMA_50','EMA_200')}
CONFIGS = {'Tabular Q-Learning': [dict(), dict(max_stock_allocation=.8, lambda_dd=.1, lambda_turnover=.001, min_holding_period=5)],
           'Original Double DQN': [dict()],
           'EMA-guided Double DQN': [dict(regime_filter=True)],
           'Risk-aware EMA-guided Double DQN': [dict(regime_filter=True, max_stock_allocation=a, lambda_dd=.1, lambda_turnover=.001, min_holding_period=5, reentry_cooldown=3, trailing_stop_pct=.08) for a in (.6,.8,1.)]}


def load_market(root):
    root = Path(root)
    df = pd.read_csv(root/'data/processed/RELIANCE_NS_FEATURES.csv', index_col=0, parse_dates=True).sort_index()
    # Use raw history for EMA warm-up, without changing Notebook 02 output.
    raw = pd.read_csv(root/'data/raw/RELIANCE_NS_2015_2025.csv', index_col=0, parse_dates=True).sort_index()
    assert raw.index.is_unique and df.index.is_unique
    for n in (20,50,200):
        df[f'EMA_{n}'] = raw.Close.ewm(span=n, adjust=False, min_periods=n).mean().reindex(df.index)
        df[f'EMA_{n}_Distance'] = df.Close / df[f'EMA_{n}'] - 1
    for n in (20,50):
        df[f'SMA_{n}_Distance'] = df.Close / df[f'SMA_{n}'] - 1
    df['EMA_20_50'] = df.EMA_20 / df.EMA_50 - 1
    df['EMA_50_200'] = df.EMA_50 / df.EMA_200 - 1
    df['EMA_20_Slope'] = df.EMA_20.pct_change(5, fill_method=None)
    df['MACD_Histogram_Relative'] = df.MACD_Histogram / df.Close
    df = prepare_execution_prices(df).dropna(subset=FEATURES)
    assert np.isfinite(df[FEATURES].to_numpy()).all()
    return df


def split_market(df):
    parts = (df.loc[:'2021-12-31'], df.loc['2022':'2023'], df.loc['2024':'2025'])
    assert min(map(len, parts)) > 252
    return parts


def environment(data, config=None, **kwargs):
    return TradingEnvironment(data, FEATURES, CAPITAL, FEE, portfolio_mode='allocation', risk_aware_observation=True, **(config or {}), **kwargs)


def rule_policy(pair):
    def policy(env, obs):
        if pair is None:
            return 1 if env.current_idx == env.start_idx else 0
        row = env.data.iloc[env.current_idx]
        bullish = row[pair[0]] > row[pair[1]]
        return 1 if bullish and not env.shares else 2 if not bullish and env.shares else 0
    return policy


def evaluate(data, policy, config=None):
    env = environment(data, config)
    obs, _ = env.reset()
    done = False
    while not done:
        obs, _, done, _, _ = env.step(int(policy(env, obs)))
    equity = pd.Series(env.portfolio_history, index=env.date_history, name='Equity')
    r = equity.pct_change().dropna()
    dd = 1-equity/equity.cummax()
    years = (equity.index[-1]-equity.index[0]).days/365.25
    cagr = (equity.iloc[-1]/CAPITAL)**(1/years)-1
    trades = pd.DataFrame(env.trade_log, columns=['date','action','shares','price','transaction_cost','trade_value','turnover','requested_action','forced_exit_reason'])
    metrics = dict(Return_Pct=100*(equity.iloc[-1]/CAPITAL-1), Net_Profit=equity.iloc[-1]-CAPITAL,
                   Final_Equity=equity.iloc[-1], Max_Drawdown_Pct=100*dd.max(), CAGR_Pct=100*cagr,
                   Sharpe=r.mean()/r.std()*np.sqrt(252) if r.std()>0 else np.nan,
                   Calmar=cagr/dd.max() if dd.max()>0 else np.nan,
                   Transactions=len(trades), Completed_Trades=int((trades.action=='SELL').sum()),
                   Turnover=env.total_turnover, Fees=env.total_transaction_costs,
                   Exposure_Pct=100*np.mean(np.array(env.shares_history)>0))
    return metrics, equity, trades


def score(m):
    return m['Return_Pct'] - .75*m['Max_Drawdown_Pct'] - .15*m['Turnover']


def state(env):
    row = env.data.iloc[env.current_idx]
    return (int(np.digitize(row.RSI_14,[30,70])), int(row.EMA_20_50>0),
            int(row.EMA_50_200>0), int(row.MACD_Histogram_Relative>0),
            int(env.shares>0), int(env._global_drawdown()>=.05),
            int(env.days_held>=env.min_holding_period), int(env._cooldown_remaining()>0))


Q_SHAPE = (3,2,2,2,2,2,2,2,3)


class DQN(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(len(FEATURES)+6,64), nn.ReLU(), nn.Linear(64,64), nn.ReLU(), nn.Linear(64,3))

    def forward(self, x):
        return self.network(x)


def normalization(train):
    mean = train[FEATURES].mean().to_numpy(np.float32)
    std = train[FEATURES].std(ddof=0).to_numpy(np.float32)
    return mean, np.where(std>1e-8,std,1).astype(np.float32)


def normalize(obs, mean, std):
    obs = obs.copy()
    obs[:len(FEATURES)] = (obs[:len(FEATURES)]-mean)/std
    return obs


def policy_for(model, mean, std):
    def policy(env, obs):
        if isinstance(model,np.ndarray):
            values = model[state(env)]
        else:
            with torch.no_grad():
                values = model(torch.from_numpy(normalize(obs,mean,std))).numpy()
        return int(np.argmax(np.where(env.action_mask(),values,-np.inf)))
    return policy


def train_agent(train, val, config, seed, episodes, tabular=False):
    rng = np.random.default_rng(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    mean,std = normalization(train)
    model = np.zeros(Q_SHAPE) if tabular else DQN()
    if not tabular:
        target = DQN()
        target.load_state_dict(model.state_dict())
        optimizer = torch.optim.Adam(model.parameters(),lr=.0005)
        replay = deque(maxlen=50000)
    best_score, best, steps = -np.inf, None, 0
    history = []
    for ep in range(episodes):
        start = int(rng.integers(0,len(train)-252))
        env = environment(train,config,start_idx=start,end_idx=start+252)
        obs,_ = env.reset(seed=seed+ep)
        done = False
        while not done:
            mask = env.action_mask()
            eps = max(.05,1-.95*steps/max(1,episodes*252*.8))
            action = int(rng.choice(np.flatnonzero(mask))) if rng.random()<eps else policy_for(model,mean,std)(env,obs)
            old_state = state(env) if tabular else normalize(obs,mean,std)
            nxt,reward,done,_,info = env.step(action)
            next_mask = env.action_mask()
            if tabular:
                new_state = state(env)
                expected = reward if done else reward+.99*np.max(model[new_state][next_mask])
                model[old_state+(action,)] += .1*(expected-model[old_state+(action,)])
            else:
                replay.append((old_state,action,reward,normalize(nxt,mean,std),done,next_mask))
                if len(replay)>=1000 and steps%4==0:
                    x,a,r,y,d,m = zip(*random.sample(replay,64))
                    x,y = torch.tensor(np.stack(x)),torch.tensor(np.stack(y))
                    a,r,d,m = torch.tensor(a),torch.tensor(r,dtype=torch.float32),torch.tensor(d),torch.tensor(np.stack(m))
                    with torch.no_grad():
                        chosen = model(y).masked_fill(~m,-torch.inf).argmax(1)
                        expected = r+.99*(~d)*target(y).gather(1,chosen[:,None]).squeeze(1)
                    loss = nn.functional.smooth_l1_loss(model(x).gather(1,a[:,None]).squeeze(1),expected)
                    optimizer.zero_grad(); loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(),1.)
                    optimizer.step()
                if steps%1000==0:
                    target.load_state_dict(model.state_dict())
            obs = nxt
            steps += 1
        if (ep+1)%10==0 or ep==episodes-1:
            metrics,_,_ = evaluate(val,policy_for(model,mean,std),config)
            value = score(metrics)
            history.append(dict(Episode=ep+1,Seed=seed,Score=value,**metrics))
            if value>best_score:
                best_score = value
                best = model.copy() if tabular else {k:v.detach().clone() for k,v in model.state_dict().items()}
    if tabular:
        model = best
    else:
        model.load_state_dict(best)
    return model, pd.DataFrame(history)


def slug(name):
    return name.lower().replace(' ','_').replace('-','_')


def run_training(train,val,folder,seeds=(42,43,44),episodes=100):
    folder = Path(folder); folder.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    mean,std = normalization(train)
    np.savez(folder/'normalization.npz',mean=mean,std=std)
    for name,configs in CONFIGS.items():
        candidates = []
        for i,config in enumerate(configs):
            models,rows,histories = [],[],[]
            for seed in seeds:
                model,history = train_agent(train,val,config,seed,episodes,name=='Tabular Q-Learning')
                metrics,_,_ = evaluate(val,policy_for(model,mean,std),config)
                models.append(model); rows.append(dict(Config=i,Seed=seed,Score=score(metrics),**metrics))
                histories.append(history.assign(Config=i))
            candidates.append((np.mean([r['Score'] for r in rows]),config,models,rows,histories))
        best = max(candidates,key=lambda c:c[0])
        out = folder/slug(name); out.mkdir(exist_ok=True)
        (out/'config.json').write_text(json.dumps(dict(risk=best[1],seeds=list(seeds),features=FEATURES,episodes=episodes),indent=2))
        pd.DataFrame([r for c in candidates for r in c[3]]).to_csv(out/'validation.csv',index=False)
        pd.concat([h for c in candidates for h in c[4]]).to_csv(out/'history.csv',index=False)
        for seed,model in zip(seeds,best[2]):
            if isinstance(model,np.ndarray): np.save(out/f'{seed}.npy',model)
            else: torch.save(model.state_dict(),out/f'{seed}.pth')
        print(name, 'selected mean validation score:',round(best[0],3),flush=True)


def load_agents(folder,name):
    folder = Path(folder)
    stats = np.load(folder/'normalization.npz')
    out = folder/slug(name)
    config = json.loads((out/'config.json').read_text())
    assert config['features']==FEATURES
    for seed in config['seeds']:
        if name=='Tabular Q-Learning': model=np.load(out/f'{seed}.npy')
        else:
            model=DQN(); model.load_state_dict(torch.load(out/f'{seed}.pth',map_location='cpu',weights_only=True)); model.eval()
        yield seed,policy_for(model,stats['mean'],stats['std']),config['risk']
