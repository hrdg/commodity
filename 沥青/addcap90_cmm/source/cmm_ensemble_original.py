"""Replay fixed CMM ensembles on the archived BU roll ledger."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT.parent
OUT = ROOT / 'results'
SPEC = json.loads((ROOT / 'strategy.json').read_text())
RB = RUNS / 'asphalt_bu_risk_budget_v1'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def aggregate(x, budget):
    a = x.fillna(0)
    w = np.sign(a).mul(budget, axis=0)
    w['BH'], w['Long15'] = 1., budget
    for name, cols in SPEC['groups'].items():
        legs = a[cols]
        w[name+'avg'] = np.sign(legs).mean(axis=1)*budget
        w[name+'vote'] = np.sign(np.sign(legs).sum(axis=1))*budget
        w[name+'score'] = np.sign(legs.mean(axis=1))*budget
    for method in SPEC['methods']:
        w['DO'+method] = (w['D'+method]+w['O'+method])/2
    return w


def intervals(ret, refs):
    cfg = SPEC['bootstrap']
    rng = np.random.default_rng(cfg['seed'])
    dif = pd.DataFrame({k:252*(ret[k]-ret[v]) for k,v in refs.items()})
    n = len(ret)
    mu = dif.mean().to_numpy()
    rows = []
    for b in cfg['blocks']:
        starts = rng.integers(n, size=(cfg['draws'], int(np.ceil(n/b)), 1))
        ix = (starts+np.arange(b)).reshape(len(starts), -1)[:,:n] % n
        sims = np.array([dif.to_numpy()[block].mean(axis=1) for block in np.array_split(ix,20)])
        sims = sims.reshape(len(starts),-1)
        radius = np.quantile(abs(sims-mu).max(axis=1),.95)
        for k,center in zip(dif,mu):
            rows.append(dict(strategy=k,reference=refs[k],block=b,annual_mean_delta=center,
                             low=center-radius,high=center+radius))
    return pd.DataFrame(rows)


def main():
    assert not SPEC['formal_use']
    OUT.mkdir(exist_ok=True)
    module = RB/'code/run.py'
    spec = importlib.util.spec_from_file_location('rb',module)
    rb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rb)
    path = RB/'results/path.csv'
    weights = RUNS/'asphalt_rulebased_ts_sharpcombine_v1/results/weights.csv'
    files = [ROOT/'strategy.json', Path(__file__),module,path,weights]
    route = pd.read_csv(path,index_col='date',parse_dates=['date','asof']).loc[SPEC['start']:SPEC['end']]
    l = pd.read_csv(weights,index_col='signal_date',parse_dates=['signal_date']).Long15
    i = l.index.get_loc(route['asof'].iloc[0])
    l = l.iloc[i-1:i+len(route)]
    assert l.index[1:].equals(pd.DatetimeIndex(route['asof'])) and len(route)==652
    assert l.between(0,1).all() and l.index.is_unique
    x = pd.DataFrame(index=l.index)
    old = []
    for family, mapping in SPEC['inputs'].items():
        src = RUNS/('asphalt_cmm_'+family+'_v1')/'results'
        signals, daily = src/'signals.csv.gz',src/'daily.csv.gz'
        files.extend([signals,daily])
        rev = {v:k for k,v in mapping.items()}
        q = pd.read_csv(signals,index_col='date',parse_dates=['date'],usecols=['date',*rev])
        assert q.index.is_unique and l.index.isin(q.index).all()
        x = x.join(q.rename(columns=rev))
        for chunk in pd.read_csv(daily,parse_dates=['date','signal_date'],chunksize=100000):
            selected = chunk[chunk.strategy.isin(rev)]
            if len(selected):
                old.append(selected.replace({'strategy':rev}))
    assert np.isfinite(x.dropna().to_numpy()).all()
    w = aggregate(x,l)
    cut = pd.Timestamp('2025-06-30')
    pd.testing.assert_frame_equal(w.loc[:cut],aggregate(x.loc[:cut],l.loc[:cut]))
    refs = {g+m:v for g,v in SPEC['reference'].items() for m in SPEC['methods']}
    assert w[list(refs)].abs().le(l+1e-12,axis=0).all().all()
    d = pd.concat([rb.ledger(route,w,sc) for sc in SPEC['scenarios']],ignore_index=True)
    assert (d.signal_date < d.date).all()
    assert d.groupby(['strategy','scenario']).size().eq(652).all()
    keys = ['strategy','scenario','date']
    a = pd.concat(old).set_index(keys).sort_index()
    z = d[d.strategy.isin(x.columns)].set_index(keys).sort_index()
    assert len(a)==13692 and a.index.equals(z.index) and a.index.is_unique
    for col in ['signal_date','contract','lots','traded_lots']:
        assert a[col].equals(z[col]),col
    errors = (a[['equity','fee','target']]-z[['equity','fee','target']]).abs().max()
    assert errors.equity < 1e-5 and errors.fee < 1e-7 and errors.target < 1e-12
    prev = d.groupby(['scenario','strategy']).equity.shift().fillna(1e6)
    np.testing.assert_allclose(d.equity-prev,d.overnight+d.intraday-d.fee,atol=1e-7,rtol=0)
    base = d[d.scenario=='base']
    rets = base.pivot(index='date',columns='strategy',values='ret')
    exposure = base.groupby('strategy').exposure.apply(lambda s:s.abs().mean())
    matched = pd.DataFrame({k:w[v]*min(1,exposure[k]/exposure[v]) for k,v in refs.items()})
    scaled = rb.ledger(route,matched,'base')
    diag = pd.DataFrame([dict(strategy=k,reference=refs[k],**rb.perf(g))
                         for k,g in scaled.groupby('strategy')])
    stats = []
    for (name,sc),g in d.groupby(['strategy','scenario']):
        for label,piece in [('full',g),('ex2026',g[g.date.dt.year<2026]),*g.groupby(g.date.dt.year)]:
            stats.append(dict(strategy=name,scenario=sc,period=label,**rb.perf(piece)))
    metrics = pd.DataFrame(stats)
    pairs = intervals(rets,refs)
    direction = np.sign(x.iloc[1:].fillna(0))
    checks = dict(parent_rows=len(a),max_error=errors.to_dict(),days=len(route),
                  missing=x.isna().sum().to_dict(),agreement_days={
                      k:int(direction[cols].nunique(axis=1).eq(1).sum()) for k,cols in SPEC['groups'].items()},
                  opposite_vote_days=int((w.Dvote.iloc[1:]*w.Ovote.iloc[1:]<0).sum()),
                  paired_positive_both=int(pairs.groupby('strategy').low.min().gt(0).sum()),
                  upstream_pit='PARTIAL',independent_forward='NOT_RUN',
                  sources={str(f.relative_to(RUNS)):sha(f) for f in files})
    for fname,frame in [('metrics',metrics),('scaled_reference',diag),('paired',pairs)]:
        frame.to_csv(OUT/(fname+'.csv'),index=False)
    x.to_csv(OUT/'scores.csv')
    w.to_csv(OUT/'targets.csv')
    rets.corr().to_csv(OUT/'correlations.csv')
    d.to_csv(OUT/'daily.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    (OUT/'validation.json').write_text(json.dumps(checks,indent=2,ensure_ascii=False)+'\n')
    print(metrics.query("scenario=='base' and period=='full'")[['strategy','net','ann','sharpe','mdd','exposure']].round(5).to_string(index=False))
    print({k:v for k,v in checks.items() if k!='sources'})


if __name__ == '__main__':
    main()
