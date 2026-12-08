"""Write complete monitoring snapshots before replacing the previous file."""
import json
import os
from pathlib import Path
import tempfile

def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as out:
        json.dump(value, out, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(out.name, path)
