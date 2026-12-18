import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def chart_city_bar(tickets):
    df=tickets[tickets.resolution_hours.notna()].copy()
    df.resolution_hours=pd.to_numeric(df.resolution_hours)
    cities=["Bengaluru","Delhi","Hyderabad","Mumbai"]
    means=df[df.city.isin(cities)].groupby("city").resolution_hours.mean().reindex(cities)
    fig,ax=plt.subplots()
    ax.bar(means.index,means.values)
    ax.set_ylim(bottom=0)
    ax.set_title("Metro mean resolution: %.1f hours"%means.mean())
    ax.set_ylabel("Mean resolution hours")
    return fig

def chart_resolution_hist(tickets):
    x=pd.to_numeric(tickets.resolution_hours,errors="coerce").dropna()
    fig,ax=plt.subplots()
    ax.hist(x,bins=30)
    ax.set_title("Resolution distribution: median %.1f hours"%x.median())
    ax.set_xlabel("Resolution hours")
    return fig

def chart_corr_heatmap(features):
    cols=["tenure_months","monthly_charges_inr","support_calls_30d","autopay","tickets_90d","avg_resolution_hours","high_priority_tickets","usage_change_pct","usage_3m_avg_gb","churned"]
    d=features[cols].apply(pd.to_numeric,errors="coerce")
    corr=d.corr()
    fig,ax=plt.subplots(figsize=(8,6))
    im=ax.imshow(corr,aspect="auto",vmin=-1,vmax=1)
    ax.set_xticks(range(len(cols)),cols,rotation=90); ax.set_yticks(range(len(cols)),cols)
    ax.set_title("Feature correlation: %.2f max |r|"%corr.where(~np.eye(len(cols),dtype=bool)).abs().max().max())
    fig.colorbar(im,ax=ax)
    return fig