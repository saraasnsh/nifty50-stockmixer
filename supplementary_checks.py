"""Extra checks computed only from results_final/daily_values.csv and table3_significance.csv."""
import sys, numpy as np, pandas as pd, statsmodels.api as sm
R=sys.argv[1]
d=pd.read_csv(f"{R}/daily_values.csv",parse_dates=["Date"]).set_index("Date")
PER=["Pre-COVID","COVID","Post-COVID"]
def nw(x):
    x=np.asarray(x.dropna()); L=int(4*(len(x)/100)**(2/9))
    m=sm.OLS(x,np.ones(len(x))).fit(cov_type="HAC",cov_kwds={"maxlags":L}); return m.params[0],m.tvalues[0],m.pvalues[0],m.bse[0]
def holm(p):
    p=np.asarray(p);o=np.argsort(p);a=np.empty(len(p));a[o]=np.minimum(1,np.maximum.accumulate(p[o]*(len(p)-np.arange(len(p)))));return a
t3=pd.read_csv(f"{R}/table3_significance.csv")
print("A) recompute mean IC and t against table 3")
bad=0
for _,r in t3[t3.Test=="IC different from 0"].iterrows():
    m,t,p,_=nw(d.loc[d.Period==r.Period,"IC "+r.Model]); bad+=abs(m-r.iloc[3])>1e-6 or abs(t-r.t)>1e-3
print("mismatches:",bad)
print("B) Holm over ALL tests in table 3 (n=%d)"%len(t3)); t3["p_all"]=holm(t3.p); print(t3[t3.p<.02][["Test","Period","Model","p","p_holm","p_all"]].to_string(index=False))
print("C) standard error of mean IC and smallest IC detectable with 80% power (2.8 x SE)")
for p in PER:
    for n in ["StockMixer","LSTM","ARIMA"]:
        se=nw(d.loc[d.Period==p,"IC "+n])[3]; print(p,n,"SE",round(se,4),"MDE",round(2.8*se,4))
print("D) top-10 portfolio minus equal weight, gross daily return (bp/day)"); rows=[]
M=["ARIMA","LSTM","StockMixer","LSTM + Macro","StockMixer + Macro"]
for p in PER:
    q=d[d.Period==p]
    for n in M: m,t,pv,_=nw(q["Return "+n]-q["Return equal weight"]); rows.append((p,n,m*1e4,t,pv))
g=pd.DataFrame(rows,columns=["Period","Model","bp per day","t","p"]); g["p_holm"]=holm(g.p); print(g.round(3).to_string(index=False)); g.to_csv("table9_gross_vs_equal_weight.csv",index=False)
a=pd.read_csv(f"{R}/all_metrics.csv"); cols=["Period","Model"]+[c for c in a if c.startswith("turnover") and not c.endswith("_sd")]+["SR@3_5bps","SR@5_5bps","SR@10_5bps"]; print(a[cols].round(3).to_string(index=False))
g2=g.merge(a[["Period","Model","turnover@10"]]); g2["breakeven bps/side"]=g2["bp per day"]/g2["turnover@10"]; print(g2.round(2).to_string(index=False))
print("E) annual"); y=d.groupby(d.index.year); print(y[["IC "+m for m in M]].mean().round(4)); 
print("ann gross ret EW",(d.groupby("Period")["Return equal weight"].mean()*25200).round(2).to_dict())
print("full-sample IC",{m:[round(v,4) for v in nw(d["IC "+m])[:3]] for m in M})
