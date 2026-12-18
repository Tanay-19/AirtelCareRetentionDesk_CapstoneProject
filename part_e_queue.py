import json,os
import pandas as pd

def main():
    os.makedirs("outputs",exist_ok=True)
    extracted=pd.read_csv("outputs/extraction_results.csv",keep_default_na=False)
    extracted=extracted[extracted.status=="accepted"]
    tickets=pd.read_csv("data/clean/tickets.csv",keep_default_na=False)
    scores=pd.read_csv("outputs/churn_scores.csv")
    features=pd.read_csv("outputs/subscriber_features.csv")
    d=extracted.merge(tickets[["ticket_id","subscriber_id","created_at"]],on="ticket_id").merge(scores,on="subscriber_id").merge(features[["subscriber_id","churned"]],on="subscriber_id")
    urgency_order={"urgent":0,"normal":1,"low":2}; risk_order={"High":0,"Medium":1,"Low":2}
    d["u"]=d.urgency.map(urgency_order); d["r"]=d.risk_band.map(risk_order)
    urgency=d.sort_values(["u","created_at","ticket_id"]).head(25)
    risk=d.sort_values(["u","r","created_at","ticket_id"]).head(25)
    risk[["ticket_id","subscriber_id","urgency","issue_type","risk_band","churn_probability"]].to_csv("outputs/priority_queue.csv",index=False)
    base=features.churned.mean()
    def rate(x):
        z=x.drop_duplicates("subscriber_id")
        return len(z),z.churned.mean()
    un,ur=rate(urgency); rn,rr=rate(risk)
    low=int((urgency.risk_band=="Low").sum())
    result={"base_churn_rate":float(base),"urgency_only_distinct_subscribers":int(un),"urgency_only_churn_rate":float(ur),
      "risk_aware_distinct_subscribers":int(rn),"risk_aware_churn_rate":float(rr),"risk_aware_lift":float(rr/base),
      "urgency_only_low_band_tickets":low}
    with open("outputs/queue_evaluation.json","w") as f: json.dump(result,f,indent=2)
if __name__=="__main__": main()
