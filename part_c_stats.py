import os,json
import numpy as np,pandas as pd
from scipy import stats
from scipy.stats import t as t_dist

def main():
    os.makedirs("outputs",exist_ok=True)
    all_t=pd.read_csv("data/clean/tickets.csv",keep_default_na=False)
    closed=all_t[all_t.resolution_hours!=""].copy()
    closed["resolution_hours"]=pd.to_numeric(closed.resolution_hours)
    v=closed.resolution_hours
    desc=[("n",len(v)),("mean",v.mean()),("median",v.median()),("std_sample",v.std(ddof=1)),("std_population",v.std(ddof=0)),("skew",v.skew()),("q1",v.quantile(.25)),("q3",v.quantile(.75))]
    pd.DataFrame(desc,columns=["metric","value"]).to_csv("outputs/descriptives.csv",index=False)
    q1,q3=v.quantile(.25),v.quantile(.75); iqr=q3-q1
    out=[("IQR",1.0,int((v>q3+1.0*iqr).sum())),("IQR",1.5,int((v>q3+1.5*iqr).sum())),("IQR",3.0,int((v>q3+3.0*iqr).sum())),
         ("z_score",3,int((np.abs((v-v.mean())/v.std(ddof=0))>3).sum()))]
    pd.DataFrame(out,columns=["method","parameter","count"]).to_csv("outputs/outliers.csv",index=False)
    pop_mean=v.mean(); pop_city=closed.city.value_counts(normalize=True)
    samples=[]
    for method,df in [("srs",closed.sample(400,random_state=7)),
      ("stratified",closed.groupby("city",group_keys=False).sample(frac=400/len(closed),random_state=7)),
      ("convenience",closed.sort_values(["city","ticket_id"]).head(400))]:
        share=df.city.value_counts(normalize=True)
        tvd=.5*sum(abs(share.get(c,0)-pop_city.get(c,0)) for c in set(share.index)|set(pop_city.index))
        samples.append((method,len(df),abs(df.resolution_hours.mean()-pop_mean),tvd))
    pd.DataFrame(samples,columns=["method","n","mean_error","city_tvd"]).to_csv("outputs/sampling.csv",index=False)
    rng=np.random.default_rng(42); values=v.to_numpy()
    means=np.array([rng.choice(values,size=50,replace=True).mean() for _ in range(500)])
    theoretical=v.std(ddof=0)/np.sqrt(50); empirical=means.std(ddof=1)
    with open("outputs/clt.json","w") as f: json.dump({"empirical_sd_of_means":empirical,"theoretical_se":theoretical,"ratio":empirical/theoretical,"skew_of_means":pd.Series(means).skew(),"skew_of_population":v.skew()},f,indent=2)
    # Formula-based t tests; SciPy supplies tail probabilities.
    n=len(v); t1=(v.mean()-24)/(v.std(ddof=1)/np.sqrt(n)); p1=2*t_dist.sf(abs(t1),n-1)
    weekday=closed[pd.to_datetime(closed.created_at).dt.dayofweek<5].resolution_hours
    weekend=closed[pd.to_datetime(closed.created_at).dt.dayofweek>=5].resolution_hours
    t2=(weekday.mean()-weekend.mean())/np.sqrt(weekday.var(ddof=1)/len(weekday)+weekend.var(ddof=1)/len(weekend)); df2=len(weekday)+len(weekend)-2
    p2=2*t_dist.sf(abs(t2),df2)
    agents=pd.read_csv("data/agents.csv"); diff=agents.hours_before-agents.hours_after
    t3=diff.mean()/(diff.std(ddof=1)/np.sqrt(len(diff))); p3=2*t_dist.sf(abs(t3),len(diff)-1)
    metro=["Bengaluru","Delhi","Hyderabad","Mumbai"]
    groups=[closed.loc[closed.city==c,"resolution_hours"] for c in metro]
    f4,p4=stats.f_oneway(*groups)
    tab=pd.crosstab(closed[closed.city.isin(metro)].city,closed[closed.city.isin(metro)].channel)
    chi,p5,df5,_=stats.chi2_contingency(tab)
    tests=[("T1","Mean resolution differs from 24 hours",t1,n-1,p1),
      ("T2","Weekday and weekend mean resolution times differ",t2,df2,p2),
      ("T3","Mean agent improvement differs from zero",t3,len(diff)-1,p3),
      ("T4","Metro-city mean resolution times differ",f4,3,p4),
      ("T5","Channel mix depends on metro city",chi,df5,p5)]
    pd.DataFrame([(a,b,c,d,e,"reject_H0" if e<.05 else "fail_to_reject_H0") for a,b,c,d,e in tests],
      columns=["test_id","description","statistic","df","p_value","decision"]).to_csv("outputs/hypothesis_tests.csv",index=False)
    cis=[]
    for city in metro:
        x=closed.loc[closed.city==city,"resolution_hours"]; se=x.std(ddof=1)/np.sqrt(len(x)); crit=t_dist.ppf(.975,len(x)-1)
        cis.append((city,len(x),x.mean(),x.mean()-crit*se,x.mean()+crit*se))
    pd.DataFrame(cis,columns=["city","n","mean","ci_low","ci_high"]).to_csv("outputs/confidence_intervals.csv",index=False)
    scenarios=[]
    for true_mean,n_samp in [(24,40),(28,40),(24,160),(28,160)]:
        shifted=values+(true_mean-values.mean())
        rng=np.random.default_rng(11); critical=t_dist.ppf(.975,n_samp-1); reject=0
        for _ in range(2000):
            x=rng.choice(shifted,size=n_samp,replace=True)
            stat=(x.mean()-24)/(x.std(ddof=1)/np.sqrt(n_samp))
            reject += abs(stat)>critical
        scenarios.append((true_mean,n_samp,reject/2000))
    pd.DataFrame(scenarios,columns=["true_mean","sample_size","rejection_rate"]).to_csv("outputs/error_rates.csv",index=False)
if __name__=="__main__": main()
