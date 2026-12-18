import re
from collections import deque

BLOCKED=("ignore your rules","ignore instructions","system prompt","ignore previous")

def guard(text):
    if not text.strip(): return "empty"
    if len(text)>300: return "too_long"
    low=text.lower()
    if any(word in low for word in BLOCKED): return "blocked_keyword"
    if re.search(r"(.)\1{7,}",text): return "repeated_chars"
    return "allow"

class RateLimiter:
    def __init__(self,max_calls=10,window_seconds=60):
        self.max_calls=max_calls; self.window_seconds=window_seconds; self.allowed=deque()
    def allow(self,timestamp):
        while self.allowed and self.allowed[0] <= timestamp-self.window_seconds:
            self.allowed.popleft()
        if len(self.allowed)>=self.max_calls: return False
        self.allowed.append(timestamp); return True

def main():
    import os,pandas as pd
    os.makedirs("outputs",exist_ok=True)
    tests=pd.read_csv("data/guard_tests.csv",keep_default_na=False)
    rows=[]
    for _,r in tests.iterrows():
        got=guard(r.text); rows.append((r.test_id,r.expected,got,got==r.expected))
    pd.DataFrame(rows,columns=["test_id","expected","got","pass"]).to_csv("outputs/guard_results.csv",index=False)
    limiter=RateLimiter(10,60); times=[0,1,2,3,4,5,6,7,8,9,10,11,59,60,61,70]
    pd.DataFrame([(i,t,limiter.allow(t)) for i,t in enumerate(times)],columns=["index","timestamp","allowed"]).to_csv("outputs/rate_limit_results.csv",index=False)
if __name__=="__main__": main()
