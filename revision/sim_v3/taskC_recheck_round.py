"""Recheck published tables with half-up rounding."""
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import json
import pandas as pd
from io import StringIO

# Reuse the checker after replacing round helpers.
import taskC_check_tables as T

def half_up(x, n):
    q = Decimal("1").scaleb(-n)
    return float(Decimal(str(float(x))).quantize(q, rounding=ROUND_HALF_UP))

T.r1 = lambda x: half_up(x, 1)
T.r2 = lambda x: half_up(x, 2)
T.r3 = lambda x: half_up(x, 3)
T.main()
