"""Expand numeric table rows into main.tex (avoids TeX alignment input hooks)."""
import re
from pathlib import Path
root=Path(__file__).resolve().parent
s=(root/'main_template.tex').read_text()
s=re.sub(r'\\input\{(tables/[^}]+)\}',lambda m:(root/(m.group(1)+'.tex')).read_text().rstrip(),s)
(root/'main.tex').write_text(s)
