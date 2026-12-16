import os,sys,numpy as np,pandas as pd,matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, statsmodels.api as sm
from matplotlib.patches import FancyBboxPatch
os.makedirs("figs",exist_ok=True)
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"font.family":"DejaVu Sans"})
R=sys.argv[1]; d=pd.read_csv(f"{R}/daily_values.csv",parse_dates=["Date"]).set_index("Date")
PER=["Pre-COVID","COVID","Post-COVID"]; COL={"ARIMA":"#8c8c8c","LSTM":"#d98200","StockMixer":"#1f5fbf","LSTM + Macro":"#f2b661","StockMixer + Macro":"#2e9e6b"}
def nw(x):
    x=np.asarray(x.dropna());L=int(4*(len(x)/100)**(2/9));m=sm.OLS(x,np.ones(len(x))).fit(cov_type="HAC",cov_kwds={"maxlags":L});return m.params[0],m.bse[0],m.tvalues[0],m.pvalues[0]
# IC with CI
f,ax=plt.subplots(figsize=(9,4.2))
for j,(n,c) in enumerate(COL.items()):
    v=[nw(d.loc[d.Period==p,"IC "+n]) for p in PER]; x=np.arange(3)+(j-2)*.15
    ax.errorbar(x,[a[0] for a in v],yerr=[1.96*a[1] for a in v],fmt="o",color=c,capsize=3,label=n,ms=6)
ax.axhline(0,color="black",lw=.8); ax.set_xticks(range(3)); ax.set_xticklabels(PER); ax.set_ylabel("Mean daily IC (95% interval)")
ax.legend(frameon=False,ncol=5,loc="upper center",bbox_to_anchor=(.5,1.13),fontsize=9,handletextpad=.2,columnspacing=1.2); f.tight_layout(); f.savefig("figs/ic_intervals.png",dpi=200)
# IC by year
f,ax=plt.subplots(figsize=(9,4)); cols=["ARIMA","LSTM","StockMixer","StockMixer + Macro"]
y=d[["IC "+c for c in cols]].groupby(d.index.year).mean(); y.columns=cols; y.plot.bar(ax=ax,color=[COL[c] for c in cols],rot=0,width=.8); ax.axhline(0,color="black",lw=.8); ax.set_xlabel(""); ax.set_ylabel("Mean daily IC")
ax.legend(frameon=False,ncol=4,loc="upper center",bbox_to_anchor=(.5,1.13)); f.tight_layout(); f.savefig("figs/ic_by_year.png",dpi=200)
# walk-forward
fo=pd.read_csv(f"{R}/folds.csv",parse_dates=[0,1,2,3,4,5]); f,ax=plt.subplots(figsize=(9,4.8))
import matplotlib.dates as md
for i,r in fo.iterrows():
    for a,b,c,l in [("train_min","train_max","#c9d6ea","Training"),("val_min","val_max","#f2b661","Validation"),("test_min","test_max","#1f5fbf","Test")]:
        ax.barh(i+1,(r[b]-r[a]).days,left=r[a],color=c,height=.7,label=l if i==0 else None)
ax.xaxis_date(); ax.xaxis.set_major_locator(md.YearLocator()); ax.xaxis.set_major_formatter(md.DateFormatter("%Y")); ax.invert_yaxis(); ax.set_yticks([1,5,10,15,20]); ax.set_ylabel("Round")
for t in ["2020-01-01","2023-01-01"]: ax.axvline(pd.Timestamp(t),color="black",ls=":",lw=1)
ax.legend(frameon=False,ncol=3,loc="upper center",bbox_to_anchor=(.5,1.1)); f.tight_layout(); f.savefig("figs/walk_forward.png",dpi=200)
# architecture
f,ax=plt.subplots(figsize=(10,3.6)); ax.set_xlim(0,100); ax.set_ylim(0,36); ax.axis("off")
def box(x,y,w,h,t,c): ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.4",fc=c,ec="#333",lw=1)); ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=9)
def arr(a,b): ax.annotate("",xy=b,xytext=a,arrowprops=dict(arrowstyle="-|>",color="#333",lw=1.2))
box(1,12,12,12,"Input\n41 stocks\n16 days\n5 indicators","#eeeeee"); box(18,12,12,12,"Indicator\nmixing","#c9d6ea")
for yy,t in [(25,"Time mixing\nscale 1 (16 days)"),(14.5,"Time mixing\nscale 2 (8 patches)"),(4,"Time mixing\nscale 4 (4 patches)")]:
    box(36,yy,17,7,t,"#f7dcae"); arr((30.6,18),(35.4,yy+3.5)); arr((53.6,yy+3.5),(58.4,18))
box(59,12,9,12,"Linear\nlayer\n64 units","#eeeeee"); box(74,22,11,9,"Stock mixing\n41 to 8 to 41","#bfe3d1"); arr((68.6,20),(73.4,26)); box(90,12,9,12,"Linear\nlayer\n1 score\nper stock","#eeeeee"); arr((85.6,26),(89.4,20)); arr((68.6,15),(89.4,15)); arr((13.6,18),(17.4,18))
ax.text(79,11.8,"own representation kept",ha="center",fontsize=8.5,style="italic"); f.tight_layout(); f.savefig("figs/architecture.png",dpi=200)
for n in ["StockMixer + Macro","LSTM + Macro"]:
    b=n.split(" +")[0]; print("full-sample diff",n,[round(v,4) for v in nw(d["IC "+n]-d["IC "+b])])
print("years positive",(d["IC StockMixer + Macro"].groupby(d.index.year).mean()>0).sum())
eq=(1+d["Return equal weight"]).cumprod(); print("EW",eq.iloc[-1])
