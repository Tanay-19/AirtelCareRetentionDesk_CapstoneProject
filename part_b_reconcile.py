# SQLite rounds half away from zero while pandas uses half-to-even; compare decimals with atol=0.01+1e-9.
import sqlite3,time,os
import pandas as pd
import numpy as np
import duckdb

def same(a,b,cols):
    if len(a)!=len(b): return False
    a=a.reset_index(drop=True); b=b.reset_index(drop=True)
    for c in cols:
        if pd.api.types.is_numeric_dtype(a[c]) or pd.api.types.is_numeric_dtype(b[c]):
            if not np.allclose(pd.to_numeric(a[c]),pd.to_numeric(b[c]),atol=0.01+1e-9,rtol=0): return False
        elif not a[c].fillna("").astype(str).equals(b[c].fillna("").astype(str)): return False
    return True

def main():
    con=sqlite3.connect("data/care.db")
    pd.read_csv("outputs/sql_q09_features.csv").to_csv("outputs/subscriber_features.csv",index=False)
    subs=pd.read_sql_query("SELECT * FROM subscribers ORDER BY subscriber_id",con)
    plans=pd.read_sql_query("SELECT * FROM plans",con)
    tickets=pd.read_sql_query("SELECT * FROM tickets",con)
    usage=pd.read_sql_query("SELECT * FROM monthly_usage",con)
    agents=pd.read_sql_query("SELECT * FROM agents",con)
    results=[]
    def add(q,engine,df,cols):
        sql=pd.read_csv("outputs/sql_"+q+".csv")
        results.append((q,engine,len(sql),len(df),same(sql,df,cols)))
    # q02
    x=subs.merge(plans,on="plan_id").groupby("plan_id").agg(subscribers=("subscriber_id","count"),avg_charges_inr=("monthly_charges_inr","mean"),churn_rate_pct=("churned",lambda z:100*z.mean())).reset_index()
    x=x[["plan_id","subscribers","avg_charges_inr","churn_rate_pct"]].sort_values("plan_id")
    add("q02_plan_summary","pandas",x,list(x.columns))
    x=plans.merge(subs.groupby("plan_id").size().rename("subscribers"),on="plan_id",how="left").fillna({"subscribers":0})[["plan_id","plan_name","subscribers"]].sort_values("plan_id")
    add("q03_plan_leftjoin","pandas",x,list(x.columns))
    b=set(tickets.loc[tickets.category=="billing","subscriber_id"]); r=set(tickets.loc[tickets.category=="router","subscriber_id"])
    x=pd.DataFrame([{"n_union_all":len(b)+len(r),"n_union":len(b|r),"n_intersect":len(b&r),"n_billing_only":len(b-r)}])
    add("q05_set_operations","pandas",x,list(x.columns))
    q7=subs[["city","subscriber_id","monthly_charges_inr"]].copy()
    q7["row_num"]=q7.groupby("city").monthly_charges_inr.rank(method="first",ascending=False).astype(int) # tie order corrected below
    q7=q7.sort_values(["city","monthly_charges_inr","subscriber_id"],ascending=[True,False,True])
    q7["row_num"]=q7.groupby("city").cumcount()+1
    q7["rnk"]=q7.groupby("city").monthly_charges_inr.rank(method="min",ascending=False).astype(int)
    q7["dense_rnk"]=q7.groupby("city").monthly_charges_inr.rank(method="dense",ascending=False).astype(int)
    q7["city_avg_charges_inr"]=q7.groupby("city").monthly_charges_inr.transform("mean").round(2)
    q7=q7[q7.row_num<=3][["city","subscriber_id","monthly_charges_inr","row_num","rnk","dense_rnk","city_avg_charges_inr"]].reset_index(drop=True)
    add("q07_top_per_city","pandas",q7,list(q7.columns))
    # DuckDB equivalent for q07
    ddb=duckdb.connect()
    ddb.register("subscribers_df",subs)
    dq=ddb.sql("""WITH r AS (SELECT city,subscriber_id,monthly_charges_inr,
      ROW_NUMBER() OVER(PARTITION BY city ORDER BY monthly_charges_inr DESC,subscriber_id) row_num,
      RANK() OVER(PARTITION BY city ORDER BY monthly_charges_inr DESC) rnk,
      DENSE_RANK() OVER(PARTITION BY city ORDER BY monthly_charges_inr DESC) dense_rnk,
      ROUND(AVG(monthly_charges_inr) OVER(PARTITION BY city),2) city_avg_charges_inr
      FROM subscribers_df)
      SELECT * FROM r WHERE row_num<=3 ORDER BY city,row_num""").df()
    add("q07_top_per_city","duckdb",dq,list(q7.columns))
    # q08 from long data
    u=usage.sort_values(["subscriber_id","month"]).copy()
    u["usage_sep_gb"]=u.groupby("subscriber_id").data_gb.shift(1)
    u["usage_3m_avg_gb"]=u.groupby("subscriber_id").data_gb.rolling(3,min_periods=1).mean().reset_index(level=0,drop=True)
    x=u[u.month=="2026-10"].copy()
    x["usage_change_pct"]=100*(x.data_gb-x.usage_sep_gb)/x.usage_sep_gb
    x=x.rename(columns={"data_gb":"usage_oct_gb"})[["subscriber_id","usage_oct_gb","usage_sep_gb","usage_change_pct","usage_3m_avg_gb"]].sort_values("subscriber_id")
    x["usage_change_pct"]=x.usage_change_pct.round(2); x["usage_3m_avg_gb"]=x.usage_3m_avg_gb.round(2)
    add("q08_usage_trend","pandas",x,list(x.columns))
    pd.DataFrame(results,columns=["query","engine","rows_sql","rows_other","match"]).to_csv("outputs/sql_pandas_reconciliation.csv",index=False)
    # unpaged q01
    count=pd.read_sql_query("""SELECT COUNT(*) n FROM subscribers WHERE city IN ('Delhi','Pune') AND monthly_charges_inr BETWEEN 600 AND 900 AND name LIKE 'A%'""",con).iloc[0,0]
    open("outputs/q01_unpaged_rows.txt","w").write(str(count)+"\n")
    # timings are measurements from this small local dataset
    times=[]
    def pandas_q07():
        z=subs[["city","subscriber_id","monthly_charges_inr"]].copy()
        z=z.sort_values(["city","monthly_charges_inr","subscriber_id"],ascending=[True,False,True])
        z["row_num"]=z.groupby("city").cumcount()+1
        z["rnk"]=z.groupby("city").monthly_charges_inr.rank(method="min",ascending=False)
        z["dense_rnk"]=z.groupby("city").monthly_charges_inr.rank(method="dense",ascending=False)
        z["city_avg_charges_inr"]=z.groupby("city").monthly_charges_inr.transform("mean").round(2)
        return z[z.row_num<=3]
    def pandas_q08():
        z=usage.sort_values(["subscriber_id","month"]).copy()
        z["usage_sep_gb"]=z.groupby("subscriber_id").data_gb.shift(1)
        z["usage_3m_avg_gb"]=z.groupby("subscriber_id").data_gb.rolling(3,min_periods=1).mean().reset_index(level=0,drop=True)
        z=z[z.month=="2026-10"].copy()
        z["usage_change_pct"]=100*(z.data_gb-z.usage_sep_gb)/z.usage_sep_gb
        return z
    q07_sql=open("queries.sql",encoding="utf-8").read().split("-- name: q07_top_per_city",1)[1].split("-- name:",1)[0]
    q08_sql=open("queries.sql",encoding="utf-8").read().split("-- name: q08_usage_trend",1)[1].split("-- name:",1)[0]
    functions={
      "sqlite":{"q07":lambda:pd.read_sql_query(q07_sql,con),"q08":lambda:pd.read_sql_query(q08_sql,con)},
      "pandas":{"q07":pandas_q07,"q08":pandas_q08},
      "duckdb":{"q07":lambda:ddb.sql("SELECT city,subscriber_id,monthly_charges_inr,ROW_NUMBER() OVER(PARTITION BY city ORDER BY monthly_charges_inr DESC,subscriber_id) rn FROM subscribers_df").df(),
                "q08":lambda:ddb.sql("SELECT subscriber_id,month,data_gb,LAG(data_gb) OVER(PARTITION BY subscriber_id ORDER BY month) sep FROM monthly_usage_df WHERE month='2026-10'").df()}
    }
    ddb.register("monthly_usage_df",usage)
    for engine,queries in functions.items():
        for query,func in queries.items():
            start=time.perf_counter(); func(); elapsed=time.perf_counter()-start
            times.append((engine,query,elapsed))
    pd.DataFrame(times,columns=["engine","query","seconds"]).to_csv("outputs/engine_comparison.csv",index=False)
    ddb.close(); con.close()
if __name__=="__main__": main()
