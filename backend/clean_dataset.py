from pathlib import Path
import csv
import re

base = Path(__file__).parent
in_path = base / 'emotions.csv'
out_path = base / 'emotions_clean.csv'

url_re = re.compile(r'(https?://|www\.|img\s+src|href)', re.I)
alpha_token_re = re.compile(r"[a-z']+", re.I)

def normalize(text: str) -> str:
    t = text.lower().strip()
    t = re.sub(r'\s+', ' ', t)
    return t

def is_noisy(text: str) -> bool:
    if url_re.search(text):
        return True
    tokens = alpha_token_re.findall(text)
    if len(tokens) < 4:
        return True
    non_alpha = sum(1 for ch in text if not ch.isalpha() and not ch.isspace())
    total = max(1, len(text))
    if non_alpha / total > 0.35:
        return True
    return False

def run():
    seen = set()
    rows_in = 0
    rows_out = 0
    with open(in_path, 'r', encoding='utf-8') as fin, open(out_path, 'w', encoding='utf-8', newline='') as fout:
        reader = csv.DictReader(fin)
        fieldnames = ['text', 'label']
        writer = csv.DictWriter(fout, fieldnames=fieldnames)
        writer.writeheader()
        for row in reader:
            rows_in += 1
            text = (row.get('text') or '').strip()
            label = (row.get('label') or '').strip()
            if not text or not label:
                continue
            norm = normalize(text)
            if norm in seen:
                continue
            if is_noisy(text):
                continue
            seen.add(norm)
            writer.writerow({'text': text, 'label': label})
            rows_out += 1
    print(f'Input rows: {rows_in}')
    print(f'Output rows: {rows_out}')
    print(f'Wrote cleaned dataset to {out_path}')

if __name__ == '__main__':
    run()