import json

CONTRACT = {
    "reasoning": {"type":"string","description":"one sentence"},
    "customer_name": {"type":"string_or_null"},
    "product": {"type":"string_or_null"},
    "issue_type": {"type":"enum","allowed":["billing","technical","cancellation","other"]},
    "urgency": {"type":"enum","allowed":["urgent","normal","low"]},
    "refund_requested": {"type":"boolean"},
    "amount_inr": {"type":"number_or_null"}
}

def clean_for_prompt(text):
    return " ".join(text.replace("!","").split())

def build_prompt(text, feedback=""):
    contract_json=json.dumps(CONTRACT,ensure_ascii=False)
    prefix="You extract structured information from telecom support tickets.\nWrite only valid JSON following this contract:\n"+contract_json
    if feedback: prefix += "\n"+feedback
    return prefix+"\nMESSAGE: "+clean_for_prompt(text)

def parse(raw):
    import json
    result=json.loads(raw)
    if not isinstance(result,dict):
        raise ValueError("reply must be a JSON object")
    return result

def check(result):
    problems=[]
    for key,rule in CONTRACT.items():
        if key not in result:
            problems.append("missing key: "+key); continue
        value=result[key]; typ=rule["type"]
        if typ=="string" and not isinstance(value,str): problems.append(key+" must be a string")
        elif typ=="string_or_null" and value is not None and not isinstance(value,str): problems.append(key+" must be a string or null")
        elif typ=="enum" and value not in rule["allowed"]: problems.append(key+" must be one of "+", ".join(rule["allowed"]))
        elif typ=="boolean" and not isinstance(value,bool): problems.append(key+" must be a boolean")
        elif typ=="number_or_null" and value is not None and (isinstance(value,bool) or not isinstance(value,(int,float))): problems.append(key+" must be a number or null")
    return problems
