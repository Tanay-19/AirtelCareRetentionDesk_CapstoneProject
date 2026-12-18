import os, json, hashlib, random
import pandas as pd
from pathlib import Path
from part_a_ingest import fetch_all
from mock_api import MockTicketAPI
from schema_check import SCHEMA, validate_record

RAW = "data/raw_subscribers.csv"
CLEAN = "data/clean"

def missing_mask(series):
    return series.astype(str).str.strip().isin(["", "NA", "null", "None"])

def audit():
    raw = pd.read_csv(RAW, dtype=str, keep_default_na=False)
    plans = pd.read_csv("data/plans.csv", dtype=str)
    exact = int(raw.duplicated().sum())
    dedup = raw.drop_duplicates()
    keydup = int(dedup.duplicated("subscriber_id").sum())
    def num(c): return pd.to_numeric(raw[c].replace({"":None,"NA":None,"null":None,"None":None}), errors="coerce")
    tenure, charges = num("tenure_months"), num("monthly_charges_inr")
    billed = num("total_billed_inr")
    valid = tenure.between(1,72) & (charges > 0)
    mismatch = valid & (billed != tenure*charges)
    date_bad = pd.to_datetime(raw["signup_date"], errors="coerce").isna()
    known = set(plans.plan_id)
    vals = [
      ("rows",len(raw)),("exact_duplicate_rows",exact),("key_duplicate_rows_after_exact",keydup),
      ("missing_tenure_months",int(missing_mask(raw.tenure_months).sum())),
      ("missing_monthly_charges_inr",int(missing_mask(raw.monthly_charges_inr).sum())),
      ("missing_support_calls_30d",int(missing_mask(raw.support_calls_30d).sum())),
      ("missing_plan_id",int(missing_mask(raw.plan_id).sum())),
      ("contract_distinct_raw",raw.contract.nunique()),("city_distinct_raw",raw.city.nunique()),
      ("tenure_out_of_range",int((tenure.notna() & ~tenure.between(1,72)).sum())),
      ("monthly_charges_not_positive",int((charges.notna() & (charges<=0)).sum())),
      ("billing_total_mismatch",int(mismatch.sum())),("unparseable_signup_date",int(date_bad.sum())),
      ("unknown_plan_id",int((raw.plan_id.ne("") & ~raw.plan_id.isin(known)).sum()))]
    pd.DataFrame(vals,columns=["check","value"]).to_csv("outputs/audit_report.csv",index=False)

def clean_subscribers():
    raw = pd.read_csv(RAW, dtype=str, keep_default_na=False)
    original = raw.copy()
    df = raw.copy()
    for c in df.columns:
        df[c] = df[c].astype(str).str.strip().str.replace(r"\s+"," ",regex=True)
        if c != "cancellation_reason":
            df.loc[df[c].isin(["","NA","null","None"]),c] = pd.NA
    df["name"] = df.name.fillna("").str.title()
    df["phone"] = df.phone.fillna("").str.replace(r"\D","",regex=True).str[-10:]
    df["contract"] = df.contract.fillna("").str.lower().str.replace(" ","-",regex=False).replace({"mnth-to-month":"month-to-month"})
    df["city"] = df.city.fillna("").str.title()
    exact_before=len(df); df=df.drop_duplicates(keep="first")
    exact_dropped=exact_before-len(df)
    df["_order"]=range(len(df))
    df["_updated"]=pd.to_datetime(df.last_updated,errors="coerce")
    before=len(df)
    df=df.sort_values(["_updated","_order"],kind="stable").drop_duplicates("subscriber_id",keep="last")
    stale_dropped=before-len(df)
    plans=pd.read_csv("data/plans.csv",dtype=str)
    known=set(plans.plan_id)
    missing_plan=df.plan_id.isna()
    unknown=df.plan_id.notna() & ~df.plan_id.isin(known)
    rejected=[]
    for _,r in df[missing_plan|unknown].iterrows():
        rejected.append({"entity":"subscriber","record_id":r.subscriber_id,"reason":"missing_plan_id" if pd.isna(r.plan_id) else "unknown_plan_id"})
    df=df[~(missing_plan|unknown)].copy()
    for c in ["tenure_months","monthly_charges_inr","support_calls_30d","total_billed_inr","retention_offer_declined","churned"]:
        df[c]=pd.to_numeric(df[c],errors="coerce")
    df.loc[~df.tenure_months.between(1,72),"tenure_months"]=pd.NA
    df.loc[df.monthly_charges_inr<=0,"monthly_charges_inr"]=pd.NA
    imputed={}
    for c in ["tenure_months","monthly_charges_inr","support_calls_30d"]:
        imputed[c]=df[c].isna()
    df["tenure_months"]=df.tenure_months.fillna(df.tenure_months.median())
    df["support_calls_30d"]=df.support_calls_30d.fillna(df.support_calls_30d.median())
    for plan_id,idx in df.groupby("plan_id").groups.items():
        df.loc[idx,"monthly_charges_inr"]=df.loc[idx,"monthly_charges_inr"].fillna(df.loc[idx,"monthly_charges_inr"].median())
    for c in imputed: df[c+"_imputed"]=imputed[c].astype(bool)
    parsed=pd.to_datetime(df.signup_date,errors="coerce")
    df["signup_date_invalid"]=parsed.isna()
    df["signup_date"]=parsed.dt.strftime("%Y-%m-%d").fillna("")
    df["billing_mismatch"]=(df.total_billed_inr != df.tenure_months*df.monthly_charges_inr) & ~df.tenure_months_imputed & ~df.monthly_charges_inr_imputed
    df["tenure_months"]=df.tenure_months.astype(int)
    df["support_calls_30d"]=df.support_calls_30d.astype(int)
    df["retention_offer_declined"]=df.retention_offer_declined.fillna(0).astype(int)
    df["churned"]=df.churned.astype(int)
    df["monthly_charges_inr"]=df.monthly_charges_inr.astype(float)
    df=df.sort_values("subscriber_id").reset_index(drop=True)
    cols=["subscriber_id","name","phone","city","plan_id","contract","tenure_months","monthly_charges_inr","support_calls_30d","autopay","signup_date","cancellation_reason","retention_offer_declined","churned","tenure_months_imputed","monthly_charges_inr_imputed","support_calls_30d_imputed","billing_mismatch","signup_date_invalid"]
    df[cols].to_csv(CLEAN+"/subscribers.csv",index=False)
    log={"exact_duplicates_dropped":exact_dropped,"stale_key_duplicates_dropped":stale_dropped,
      "rejected_subscribers":len(rejected),"imputed_tenure_months":int(df.tenure_months_imputed.sum()),
      "imputed_monthly_charges_inr":int(df.monthly_charges_inr_imputed.sum()),"imputed_support_calls_30d":int(df.support_calls_30d_imputed.sum()),
      "billing_mismatch_flagged":int(df.billing_mismatch.sum()),"signup_date_invalid_flagged":int(df.signup_date_invalid.sum()),
      "subscribers_out":len(df)}
    return df,log,rejected

def validation():
    rows=pd.read_csv(RAW,dtype=str,keep_default_na=False).to_dict("records")
    clean=pd.read_csv(CLEAN+"/subscribers.csv",dtype=str,keep_default_na=False).to_dict("records")
    out=[]
    for stage,data in [("raw",rows),("clean",clean)]:
        counts={}
        bad_rows=0
        for r in data:
            probs=validate_record(r,SCHEMA)
            bad_rows += bool(probs)
            for field,rule in probs: counts[(field,rule)]=counts.get((field,rule),0)+1
        for (field,rule),n in sorted(counts.items()): out.append((stage,field,rule,n))
        out.append((stage,"ALL","rows_with_any_violation",int(bad_rows)))
    pd.DataFrame(out,columns=["stage","field","rule","violations"]).to_csv("outputs/validation_report.csv",index=False)

def imputation_experiment(clean):
    raw=pd.read_csv(RAW,dtype=str,keep_default_na=False)
    good=raw[~pd.to_numeric(raw.monthly_charges_inr.replace({"":None,"NA":None,"null":None,"None":None}),errors="coerce").isna()]
    # Exclude invalid and rejected; align by subscriber key to clean truth
    good_ids=set(good.loc[pd.to_numeric(good.monthly_charges_inr,errors="coerce")>0,"subscriber_id"])
    eligible=clean[clean.subscriber_id.isin(good_ids)].sort_values("subscriber_id").copy()
    rng=random.Random(7); chosen=rng.sample(range(len(eligible)),200)
    truth=eligible.monthly_charges_inr.to_numpy()
    train=eligible.drop(index=eligible.index[chosen])
    global_mean=train.monthly_charges_inr.mean(); global_median=train.monthly_charges_inr.median()
    plan_medians=train.groupby("plan_id").monthly_charges_inr.median()
    rows=[]
    for name,pred in [("global_mean",[global_mean]*200),("global_median",[global_median]*200),
                      ("plan_median",[plan_medians[eligible.iloc[i].plan_id] for i in chosen])]:
        mae=sum(abs(truth[i]-p) for i,p in zip(chosen,pred))/200
        rows.append((name,mae))
    pd.DataFrame(rows,columns=["strategy","mae_inr"]).to_csv("outputs/imputation_experiment.csv",index=False)

def run_clean_once():
    df,log,rejected=clean_subscribers()
    os.makedirs(CLEAN,exist_ok=True)
    rows,stats=fetch_all(MockTicketAPI(),50,lambda s:None)
    tickets=pd.DataFrame(rows)
    keep=set(df.subscriber_id)
    orphan=tickets[~tickets.subscriber_id.isin(keep)]
    for _,r in orphan.iterrows(): rejected.append({"entity":"ticket","record_id":r.ticket_id,"reason":"orphan_subscriber"})
    tickets=tickets[tickets.subscriber_id.isin(keep)].copy()
    tickets["created_at"]=pd.to_datetime(tickets.created_at,errors="coerce").dt.strftime("%Y-%m-%dT%H:%M:%S")
    tickets["resolution_hours"]=tickets.resolution_hours.apply(lambda x:"" if pd.isna(x) else x)
    ticket_cols=["ticket_id","subscriber_id","created_at","category","channel","priority","city","agent_id","resolution_hours","text"]
    tickets[ticket_cols].sort_values("ticket_id").to_csv(CLEAN+"/tickets.csv",index=False)
    usage=pd.read_csv("data/monthly_usage.csv")
    bad=usage[~usage.subscriber_id.isin(keep)]
    for _,r in bad.iterrows(): rejected.append({"entity":"monthly_usage","record_id":r.subscriber_id+"|"+r.month,"reason":"orphan_subscriber"})
    usage=usage[usage.subscriber_id.isin(keep)]
    usage.to_csv(CLEAN+"/monthly_usage.csv",index=False)
    log.update(tickets_out=len(tickets),usage_rows_out=len(usage),rejected_tickets=len(orphan),rejected_usage_rows=len(bad))
    pd.DataFrame(rejected,columns=["entity","record_id","reason"]).to_csv("outputs/rejected_rows.csv",index=False)
    return log

def main():
    os.makedirs("outputs",exist_ok=True); os.makedirs(CLEAN,exist_ok=True)
    audit()
    log=run_clean_once()
    validation()
    # Imputation experiment uses the committed clean file.
    clean=pd.read_csv(CLEAN+"/subscribers.csv")
    imputation_experiment(clean)
    first=hashlib.sha256(Path(CLEAN+"/subscribers.csv").read_bytes()).hexdigest()
    run_clean_once()
    second=hashlib.sha256(Path(CLEAN+"/subscribers.csv").read_bytes()).hexdigest()
    log["sha256_run1"],log["sha256_run2"]=first,second
    with open("outputs/clean_log.json","w") as f: json.dump(log,f,indent=2)
if __name__=="__main__": main()
