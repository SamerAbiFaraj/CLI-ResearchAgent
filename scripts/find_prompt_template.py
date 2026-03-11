import langchain
from pathlib import Path
root = Path(langchain.__file__).parent

for p in root.rglob('*.py'):
    try:
        text = p.read_text(encoding='utf-8')
    except Exception:
        continue
    if 'class PromptTemplate' in text or 'PromptTemplate(' in text:
        print('found in', p.relative_to(root))
