"""Verify the complete Tokyo expanded input under base and revised wind generation."""
import hashlib
import json
import numpy as np
from scripts.paired_tokyo import verify_weather
from scripts.verify_tokyo_matrix import prepare, tokyo_annual
verify_weather()
weather=tokyo_annual.weather()
rows={}
for grade in (4,6):
    for system in ("ac4","05p"):
        model=prepare(weather,system,grade,1)
        rows[f"{grade}-{system}"]=hashlib.sha256(json.dumps(model,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()
print(json.dumps(rows,sort_keys=True))
