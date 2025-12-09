import json, numpy as np
from pathlib import Path
nb = json.loads(Path('exp1.ipynb').read_text(encoding='utf-8'))
import math
# extract history inner_iters from last run? Not stored raw; need rerun? but stored in notebook output? Not easily.
# We'll re-execute functions by reconstructing? Instead evaluate from saved history? Not stored.
print('cannot read inner_iters from file without execution history')
