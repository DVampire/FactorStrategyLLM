import numpy as np
import pandas as pd
import json

with open("strategies_merged.json", "r") as f:
    data = json.load(f)
    
for item in data:
    print(item)