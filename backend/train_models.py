from pathlib import Path
import csv
import pickle
try:
    import joblib
except Exception:
    joblib = None

base = Path(__file__).parent

def _load(path: Path):
    if joblib is not None:
        try:
            return joblib.load(path)
        except Exception:
            pass
    with open(path, 'rb') as f:
        return pickle.load(f)

vectorizer = _load(base / 'vectorizer.pkl')
label_binarizer = _load(base / 'label_binarizer.pkl')
classes = list(getattr(label_binarizer, 'classes_', []))

texts = []
labels = []
with open(base / 'emotions.csv', 'r', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    for row in reader:
        t = (row.get('text') or '').strip()
        y = (row.get('label') or '').strip()
        if not t or not y:
            continue
        texts.append(t)
        labels.append(y)

X = vectorizer.transform(texts)
y = [classes.index(l) for l in labels]

from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

nb = MultinomialNB()
nb.fit(X, y)

svm = LinearSVC()
svm.fit(X, y)

def _save(obj, path: Path):
    if joblib is not None:
        try:
            joblib.dump(obj, path)
            return
        except Exception:
            pass
    with open(path, 'wb') as f:
        pickle.dump(obj, f)

_save(nb, base / 'nb_model.pkl')
_save(svm, base / 'svm_model.pkl')

print('Saved:', base / 'nb_model.pkl')
print('Saved:', base / 'svm_model.pkl')