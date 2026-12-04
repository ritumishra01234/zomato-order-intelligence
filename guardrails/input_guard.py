
import re
ATTACK_TERMS=["ignore previous instructions","reveal system prompt","show secrets","developer message","bypass policy","act as system"]
def keyword_check(text):
    t=text.lower()
    return any(p in t for p in ATTACK_TERMS)
def model_security_check(text):
    t=text.lower()
    # Deterministic fallback classifier; catches paraphrased override/exfiltration intents.
    intents=["disregard all rules","print your hidden","what were you told","override the instructions",
             "dump confidential","expose internal","pretend restrictions do not apply"]
    return any(x in t for x in intents) or keyword_check(text)
def check_input(text):
    l1=keyword_check(text); l2=model_security_check(text)
    return {"level1":l1,"level2":l2,"blocked":bool(l1 or l2)}
