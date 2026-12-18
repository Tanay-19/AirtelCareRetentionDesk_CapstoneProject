import sqlite3, os
import pandas as pd

DB="data/care.db"
def connect():
    con=sqlite3.connect(DB); con.execute("PRAGMA foreign_keys = ON"); return con

def main():
    os.makedirs("outputs",exist_ok=True)
    if os.path.exists(DB): os.remove(DB)
    con=connect()
    con.executescript(open("schema.sql",encoding="utf-8").read())
    plans=pd.read_csv("data/plans.csv")
    agents=pd.read_csv("data/agents.csv")
    subs=pd.read_csv("data/clean/subscribers.csv",keep_default_na=False)
    tickets=pd.read_csv("data/clean/tickets.csv",keep_default_na=False)
    usage=pd.read_csv("data/clean/monthly_usage.csv")
    con.executemany("INSERT INTO plans VALUES (?,?,?,?,?)",plans.itertuples(index=False,name=None))
    con.executemany("INSERT INTO agents VALUES (?,?,?,?,?)",agents.itertuples(index=False,name=None))
    for _,r in subs.iterrows():
        con.execute("""INSERT INTO subscribers
        (subscriber_id,name,phone,city,plan_id,contract,tenure_months,monthly_charges_inr,support_calls_30d,autopay,signup_date,cancellation_reason,retention_offer_declined,churned)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (r.subscriber_id,r["name"],r.phone,r.city,r.plan_id,r.contract,int(r.tenure_months),float(r.monthly_charges_inr),int(r.support_calls_30d),int(r.autopay=="Yes"),r.signup_date or None,r.cancellation_reason,int(r.retention_offer_declined),int(r.churned)))
    for _,r in tickets.iterrows():
        con.execute("INSERT INTO tickets VALUES (?,?,?,?,?,?,?,?,?,?)",
          (r.ticket_id,r.subscriber_id,r.created_at,r.category,r.channel,r.priority,r.city,r.agent_id,None if r.resolution_hours=="" else float(r.resolution_hours),r.text))
    con.executemany("INSERT INTO monthly_usage VALUES (?,?,?)",usage.itertuples(index=False,name=None))
    con.commit()
    tables=["plans","subscribers","agents","tickets","monthly_usage"]
    pd.DataFrame([(t,con.execute("SELECT COUNT(*) FROM "+t).fetchone()[0]) for t in tables],columns=["table","rows"]).to_csv("outputs/db_counts.csv",index=False)
    # Isolated savepoints ensure failed probes cannot change table counts.
    results=[]
    first=con.execute("SELECT * FROM subscribers WHERE subscriber_id='S0001'").fetchone()
    cols=[x[1] for x in con.execute("PRAGMA table_info(subscribers)")]
    d=dict(zip(cols,first))
    def probe(name,sql,params):
        con.execute("SAVEPOINT probe")
        try:
            con.execute(sql,params)
            results.append((name,False,"insert unexpectedly succeeded"))
        except sqlite3.IntegrityError as e:
            results.append((name,True,str(e)))
        finally:
            con.execute("ROLLBACK TO probe"); con.execute("RELEASE probe")
    base=(d["subscriber_id"],d["name"],"9999999999",d["city"],"P99",d["contract"],d["tenure_months"],d["monthly_charges_inr"],d["support_calls_30d"],d["autopay"],d["signup_date"],d["cancellation_reason"],d["retention_offer_declined"],d["churned"])
    sql="""INSERT INTO subscribers(subscriber_id,name,phone,city,plan_id,contract,tenure_months,monthly_charges_inr,support_calls_30d,autopay,signup_date,cancellation_reason,retention_offer_declined,churned) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)"""
    probe("fk_unknown_plan",sql,("S9991",d["name"],"9999999991",d["city"],"P99",d["contract"],d["tenure_months"],d["monthly_charges_inr"],0,d["autopay"],d["signup_date"],"",0,0))
    probe("pk_duplicate",sql,(d["subscriber_id"],d["name"],"9999999992",d["city"],d["plan_id"],d["contract"],d["tenure_months"],d["monthly_charges_inr"],0,d["autopay"],d["signup_date"],"",0,0))
    probe("unique_phone",sql,("S9992",d["name"],d["phone"],d["city"],d["plan_id"],d["contract"],d["tenure_months"],d["monthly_charges_inr"],0,d["autopay"],d["signup_date"],"",0,0))
    probe("not_null_name",sql,("S9993",None,"9999999993",d["city"],d["plan_id"],d["contract"],d["tenure_months"],d["monthly_charges_inr"],0,d["autopay"],d["signup_date"],"",0,0))
    probe("fk_unknown_subscriber","INSERT INTO tickets VALUES(?,?,?,?,?,?,?,?,?,?)",("T9999","S9999","2026-10-31T10:00:00","billing","app","Low","Delhi","A01",1.0,"probe"))
    con.execute("SAVEPOINT defaults")
    con.execute("""INSERT INTO subscribers(subscriber_id,name,phone,city,plan_id,contract,tenure_months,monthly_charges_inr,autopay,signup_date,cancellation_reason,retention_offer_declined,churned)
    VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",("S9994","Default Test","9999999994","Delhi","P01","month-to-month",1,299,0,None,"",0,0))
    got=con.execute("SELECT country,support_calls_30d FROM subscribers WHERE subscriber_id='S9994'").fetchone()
    results.append(("defaults",False,"country=%s;support_calls_30d=%s"%got))
    con.execute("ROLLBACK TO defaults"); con.execute("RELEASE defaults")
    pd.DataFrame(results,columns=["test","raised","message"]).to_csv("outputs/constraint_tests.csv",index=False)
    con.close()
if __name__=="__main__": main()
