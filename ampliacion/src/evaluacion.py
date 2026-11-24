"""Metricas por horizonte, actividad, dia e intervalos futuros disjuntos."""
from __future__ import annotations
import numpy as np
import pandas as pd
from comun import require
from protocolo import time_ns, nonoverlap_positions

def metrics(y,p):
    y, p = np.asarray(y,dtype=float), np.asarray(p,dtype=float)
    require(len(y) and len(y)==len(p) and np.isfinite(y).all() and np.isfinite(p).all(), 'Serie de evaluacion invalida')
    require((y>=0).all() and (p>=0).all(), 'Conteos negativos')
    e = p-y
    positive = y > 0
    mu = np.maximum(p,1e-8)
    dev = mu-y
    dev[positive] += y[positive] * np.log(y[positive] / mu[positive])
    return {'n':len(y),'mae':float(np.abs(e).mean()),'rmse':float(np.sqrt((e**2).mean())),
            'bias':float(e.mean()),'poisson_deviance':float(2*dev.mean()),
            'observed_mean':float(y.mean()),'predicted_mean':float(p.mean()),
            'observed_std':float(y.std()),'predicted_std':float(p.std())}

def activity_group(y):
    return pd.cut(y,[-0.1,0,2,5,10,20,np.inf],labels=['0','1-2','3-5','6-10','11-20','>20'])

def metric_tables(predictions):
    groupcols = ['fold','seed','horizon_hours','model','split']
    summaries, daily, activity = [], [], []
    for keys, part in predictions.groupby(groupcols,dropna=False,sort=False):
        meta = dict(zip(groupcols,keys))
        part = part.sort_values('end_exclusive_utc')
        y,p = part.observed.to_numpy(),part.predicted.to_numpy()
        summaries.append({**meta,'subset':'todas',**metrics(y,p)})
        take = nonoverlap_positions(time_ns(part.end_exclusive_utc),int(meta['horizon_hours']))
        summaries.append({**meta,'subset':'objetivos_no_solapados',**metrics(y[take],p[take])})
        part = part.copy()
        part['day'] = pd.to_datetime(part.end_exclusive_utc,utc=True).dt.strftime('%Y-%m-%d')
        part['activity'] = activity_group(part.observed)
        for day, frame in part.groupby('day'):
            daily.append({**meta,'day':day,**metrics(frame.observed,frame.predicted)})
        for level, frame in part.groupby('activity',observed=True):
            activity.append({**meta,'activity':str(level),**metrics(frame.observed,frame.predicted)})
    return pd.DataFrame(summaries),pd.DataFrame(daily),pd.DataFrame(activity)

def paired_block_comparison(predictions, repetitions=500, block_days=3, seed=20261109):
    rows = []
    keys = ['fold','seed','horizon_hours','split']
    for meta_values, frame in predictions.groupby(keys):
        meta = dict(zip(keys,meta_values))
        candidate = frame[frame.model=='ssl_transformer']
        for reference in ['supervised_transformer','lstm_reference','lstm_matched','persistence','mean']:
            base = frame[frame.model==reference]
            if candidate.empty or base.empty:
                continue
            pair = candidate.merge(base,on=['window_id','end_exclusive_utc'],suffixes=('_ssl','_ref'),validate='one_to_one')
            require(len(pair)==len(candidate)==len(base), 'Modelos comparados sobre origenes distintos')
            require(np.array_equal(pair.observed_ssl,pair.observed_ref),'Etiquetas incompatibles entre modelos')
            pair['delta'] = np.abs(pair.predicted_ssl-pair.observed_ssl)-np.abs(pair.predicted_ref-pair.observed_ref)
            pair['day'] = pd.to_datetime(pair.end_exclusive_utc,utc=True).dt.floor('D')
            by_day = pair.groupby('day').delta.agg(['sum','count'])
            calendar = pd.date_range(by_day.index.min(),by_day.index.max(),freq='D')
            by_day = by_day.reindex(calendar,fill_value=0)
            sums,counts = by_day['sum'].to_numpy(),by_day['count'].to_numpy()
            ci = [None,None]
            if len(by_day)>=max(10,block_days*3):
                rng = np.random.default_rng(seed)
                draws = []
                for _ in range(repetitions):
                    starts = rng.integers(0,len(by_day)-block_days+1,size=int(np.ceil(len(by_day)/block_days)))
                    ids = np.concatenate([np.arange(s,s+block_days) for s in starts])[:len(by_day)]
                    if counts[ids].sum():
                        draws.append(sums[ids].sum()/counts[ids].sum())
                ci = [float(v) for v in np.quantile(draws,[.025,.975])]
            rows.append({**meta,'reference':reference,'n':len(pair),'delta_mae_ssl_minus_reference':float(pair.delta.mean()),
                         'ci95_low':ci[0],'ci95_high':ci[1],'block_days':block_days,'days':len(by_day),
                         'interpretation':'Negativo favorece SSL. Intervalo descriptivo por bloques; no prueba independencia sismica.'})
    return pd.DataFrame(rows)
