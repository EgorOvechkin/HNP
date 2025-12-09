import json, base64
from pathlib import Path
b64 = json.loads(Path("exp1.ipynb").read_text(encoding="utf-8"))['cells'][12]['attachments']['image.png']['image/png']
data = base64.b64decode(b64)
Path('tmp_image.png').write_bytes(data)
print('saved', len(data))
