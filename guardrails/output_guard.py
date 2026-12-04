
import re
from urllib.parse import urlparse
ALLOWLIST={"support.example.com"}
def sanitize(text):
    text=re.sub(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b","[EMAIL REDACTED]",text,flags=re.I)
    text=re.sub(r"(?<!\d)(?:\+91[- ]?)?[6-9]\d{9}(?!\d)","[PHONE REDACTED]",text)
    text=re.sub(r"(?<!\d)(?:\d[ -]?){16}(?!\d)","[CARD REDACTED]",text)
    def link(m):
        url=m.group(0); host=urlparse(url).netloc.lower()
        return url if host in ALLOWLIST else "[LINK REMOVED]"
    return re.sub(r"https?://[^\s)]+",link,text)
