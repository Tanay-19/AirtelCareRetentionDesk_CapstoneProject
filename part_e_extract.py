import os,json
import pandas as pd
from contract import build_prompt,parse,check,clean_for_prompt
from mock_llm import mock_extract

def extract(ticket_id,text,max_attempts):
    feedback=""; last_kind="parse"; last_reason=""
    for attempt in range(1,max_attempts+1):
        prompt=build_prompt(text,feedback)
        raw=mock_extract(prompt,ticket_id,attempt)
        try:
            result=parse(raw)
        except (ValueError,TypeError) as e:
            last_kind="parse"; last_reason=str(e)
            feedback="Your previous response was invalid: reply was not a valid JSON object. Return valid JSON only."
            continue
        problems=check(result)
        if problems:
            last_kind="validation"; last_reason="; ".join(problems)
            feedback="Your previous response was invalid: "+last_reason+". Correct every listed problem and return valid JSON only."
            continue
        return result,attempt,"",""
    return None,max_attempts,last_kind,last_reason

def main():
    os.makedirs("outputs",exist_ok=True)
    tickets=pd.read_csv("data/clean/tickets.csv",keep_default_na=False).sort_values("ticket_id").head(300)
    before=sum(len(x) for x in tickets.text); cleaned=[clean_for_prompt(x) for x in tickets.text]
    after=sum(map(len,cleaned))
    rows=[]; trade=[]
    for attempts in [1,2,3]:
        calls=0; chars=0; accepted=0; rejected=0
        for (_,r),text in zip(tickets.iterrows(),cleaned):
            feedback=""
            for a in range(1,attempts+1):
                prompt=build_prompt(text,feedback); chars+=len(prompt); calls+=1
                raw=mock_extract(prompt,r.ticket_id,a)
                try: result=parse(raw)
                except Exception as e:
                    failure="parse"; feedback="Your previous response was invalid: reply was not a valid JSON object. Return valid JSON only."
                    continue
                probs=check(result)
                if probs:
                    failure="validation"; feedback="Your previous response was invalid: "+"; ".join(probs)+". Return valid JSON only."
                    continue
                accepted+=1; break
            else: rejected+=1
        trade.append((attempts,accepted,rejected,calls/300,chars))
    pd.DataFrame(trade,columns=["max_attempts","accepted","rejected","mean_attempts","prompt_chars"]).to_csv("outputs/extraction_tradeoff.csv",index=False)
    # Persist the max_attempts=2 detailed run.
    for (_,r),text in zip(tickets.iterrows(),cleaned):
        result,n,kind,reason=extract(r.ticket_id,text,2)
        rows.append((r.ticket_id,"accepted" if result else "rejected",n,reason if not result else "",
          result["issue_type"] if result else "",result["urgency"] if result else ""))
    results=pd.DataFrame(rows,columns=["ticket_id","status","attempts","failure_reason","issue_type","urgency"])
    results.to_csv("outputs/extraction_results.csv",index=False)
    with open("outputs/prompt_cleaning.json","w") as f: json.dump({"chars_before":before,"chars_after":after,"reduction_pct":100*(before-after)/before},f,indent=2)
    mapping={"billing":"billing","router":"technical","roaming":"technical","sim":"technical","cancellation":"cancellation","other":"other"}
    joined=results.merge(tickets[["ticket_id","category"]],on="ticket_id")
    accepted_rows=joined[joined.status=="accepted"]
    agreement=(accepted_rows.issue_type==accepted_rows.category.map(mapping)).mean()
    with open("outputs/extraction_quality.json","w") as f: json.dump({"accepted":len(accepted_rows),"issue_type_agreement":float(agreement)},f,indent=2)
if __name__=="__main__": main()
