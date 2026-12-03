import sys, json, numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression
import xgboost as xgb
src=sys.argv[1]
df=pd.read_csv(src,low_memory=False)
df['timestamp']=pd.to_datetime(df.timestamp)
df['price']=pd.to_numeric(df.price_usd,errors='coerce')
raw=len(df)
df['hour']=df.timestamp.dt.floor('h')
counts=df.ticker.value_counts()
stable={'USDT','USDC','DAI','FDUSD','USDE','PYUSD'}
keep=[t for t,n in counts.items() if n>=5000 and t not in stable and t.isupper()]
df=df[df.ticker.isin(keep)].dropna(subset=['price']).sort_values(['ticker','hour']).drop_duplicates(['ticker','hour'],keep='last')
sent_map={'Bearish':-1,'Neutral':0,'Bullish':1}
df['sent']=df.sentiment.map(sent_map)
df['news']=pd.to_numeric(df.gnews_volume_score,errors='coerce')
out=[]
for t,g in df.groupby('ticker'):
    g=g.set_index('hour').asfreq('h')
    g['ticker']=t
    g['r']=np.log(g.price).diff()
    g['r2']=g.r**2
    g['rv_d']=np.sqrt(g.r2.rolling(24,min_periods=20).sum())          # past 24h
    g['rv_h']=g.r.abs()
    g['rv_w']=np.sqrt(g.r2.rolling(168,min_periods=140).sum()/7)       # past week, daily-scaled
    g['target']=np.sqrt(g.r2[::-1].rolling(24,min_periods=20).sum()[::-1].shift(-1))  # next 24h, no overlap
    g['sent']=g.sent.ffill(); g['news']=g.news.ffill()
    g['sent_24']=g.sent.rolling(24,min_periods=12).mean()
    out.append(g)
d=pd.concat(out).reset_index()
d=d.dropna(subset=['rv_d','rv_w','rv_h','target','sent','sent_24'])
d=d[(d.target>0)&(d.rv_d>0)]
for c in ['rv_d','rv_w','target']: d['l_'+c]=np.log(d[c])
d['l_rv_h']=np.log(d.rv_h+1e-6)
# keep one origin per ticker per day (non-overlapping targets for evaluation)
d['day']=d.hour.dt.floor('D'); d=d[d.hour.dt.hour==0]
cut=d.hour.quantile(0.7)
tr,te=d[d.hour<=cut],d[d.hour>cut]
def qlike(y,f): return float(np.mean(y**2/f**2-np.log(y**2/f**2)-1))
def mae_log(y,f): return float(np.mean(np.abs(np.log(y)-np.log(f))))
res={}
res['Naive (yesterday = tomorrow)']=te.rv_d.values
har=['l_rv_d','l_rv_w','l_rv_h']
m=LinearRegression().fit(tr[har],tr.l_target); res['HAR (linear)']=np.exp(m.predict(te[har]))
m2=LinearRegression().fit(tr[har+['sent','sent_24','news']],tr.l_target); res['HAR + sentiment']=np.exp(m2.predict(te[har+['sent','sent_24','news']]))
p=dict(n_estimators=300,max_depth=4,learning_rate=0.05,subsample=0.8,random_state=42)
x1=xgb.XGBRegressor(**p).fit(tr[har],tr.l_target); res['XGBoost']=np.exp(x1.predict(te[har]))
x2=xgb.XGBRegressor(**p).fit(tr[har+['sent','sent_24','news']],tr.l_target); res['XGBoost + sentiment']=np.exp(x2.predict(te[har+['sent','sent_24','news']]))
y=te.target.values
table={k:{'QLIKE':qlike(y,f),'MAE_log':mae_log(y,f)} for k,f in res.items()}
# Diebold-Mariano-ish: paired bootstrap of loss diff for HAR vs HAR+sent, and XGB vs naive
rng=np.random.default_rng(0)
def boot(a,b):
    la=np.abs(np.log(y)-np.log(a)); lb=np.abs(np.log(y)-np.log(b)); dd=lb-la
    bs=[dd[rng.integers(0,len(dd),len(dd))].mean() for _ in range(2000)]
    return float(np.mean(dd)),float(np.percentile(bs,5)),float(np.percentile(bs,95))
info=dict(raw_rows=raw,tickers=len(keep),eval_origins_train=len(tr),eval_origins_test=len(te),test_start=str(te.hour.min()),test_end=str(te.hour.max()),
          dup_share=None,
          sentiment_score_equals_previous_volatility=None,
          table=table,
          sent_vs_har=boot(res['HAR (linear)'],res['HAR + sentiment']),
          har_vs_naive=boot(res['Naive (yesterday = tomorrow)'],res['HAR (linear)']),
          xgb_vs_har=boot(res['HAR (linear)'],res['XGBoost']))
raw_df=pd.read_csv(src,low_memory=False)
for c in ['sentiment_score','previous_volatility']: raw_df[c]=pd.to_numeric(raw_df[c],errors='coerce')
info['sentiment_score_equals_previous_volatility']=float((raw_df.sentiment_score==raw_df.previous_volatility).mean())
raw_df['timestamp']=pd.to_datetime(raw_df.timestamp)
info['dup_share']=float(raw_df.assign(h=raw_df.timestamp.dt.floor('h')).duplicated(['ticker','h']).mean())
print(json.dumps(info,indent=1))
