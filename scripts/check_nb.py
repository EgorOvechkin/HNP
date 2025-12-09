import json
from pathlib import Path
nb=json.loads(Path('exp1.ipynb').read_text(encoding='utf-8'))
print('cells', len(nb['cells']))
print(nb['cells'][-2]['cell_type'], nb['cells'][-1]['cell_type'])
print('summary head:', ''.join(nb['cells'][-1]['source'])[:120])
