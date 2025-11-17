from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pathlib import Path
import json
import pickle
import re
try:
    import joblib
except Exception:
    joblib = None

class PredictIn(BaseModel):
    text: str

def _load(path: Path):
    if joblib is not None:
        try:
            return joblib.load(path)
        except Exception:
            pass
    with open(path, 'rb') as f:
        return pickle.load(f)

base = Path(__file__).parent
vectorizer = _load(base / 'vectorizer.pkl')
model = _load(base / 'best_model.pkl')
label_binarizer = _load(base / 'label_binarizer.pkl')
classes = list(getattr(label_binarizer, 'classes_', [])) or list(getattr(model, 'classes_', []))
nb_model = None
svm_model = None
try:
    nb_path = base / 'nb_model.pkl'
    svm_path = base / 'svm_model.pkl'
    if nb_path.exists():
        nb_model = _load(nb_path)
    if svm_path.exists():
        svm_model = _load(svm_path)
except Exception:
    nb_model = None
    svm_model = None

sad_words = {
    'sad','unhappy','depressed','miserable','lonely','cry','cries','crying','tears','down','blue','grief','heartbroken','hopeless','helpless','worthless','empty','anymore','tired','exhausted','lost','pain','hurt','hurts','missing','miss','regret','sorry'
}
disgust_words = {
    'disgust','disgusting','gross','nasty','repulsive','revolting','vile','yuck','ew','filthy','dirty','vomit','vomiting','nausea','nauseating','stink','stinks','stinky','rotten'
}
negations = {'not','never','no','none','nobody','nothing','neither','nowhere','hardly','scarcely','barely','anymore'}

def _predict_proba(m, X):
    if hasattr(m, 'predict_proba'):
        p = m.predict_proba(X)
        if getattr(p, 'ndim', 1) == 1:
            p = p.reshape(1, -1)
        return p[0]
    scores = m.decision_function(X)
    if getattr(scores, 'ndim', 1) == 1:
        scores = scores.reshape(1, -1)
    s = scores[0]
    mi = float(min(s))
    s = [float(v - mi) for v in s]
    total = sum(s) or 1.0
    return [v / total for v in s]

def _apply_rules(text, labels, probs):
    t = text.lower()
    tokens = re.findall(r"[a-z']+", t)
    token_set = set(tokens)
    idx = {l: i for i, l in enumerate(labels)}
    idx_lo = {l.lower(): i for i, l in enumerate(labels)}
    p = list(probs)
    if 'joy' in idx_lo and 'happy' in token_set and (token_set & negations or 'happy anymore' in t or ('nothing' in token_set and 'happy' in token_set)):
        i = idx_lo['joy']
        red = p[i] * 0.85
        p[i] -= red
        if 'sadness' in idx_lo:
            p[idx_lo['sadness']] += red
    if token_set & disgust_words and 'disgust' in idx_lo:
        p[idx_lo['disgust']] += 0.15
    if token_set & sad_words and 'sadness' in idx_lo:
        p[idx_lo['sadness']] += 0.15
    s = sum(p) or 1.0
    p = [max(0.0, v) for v in p]
    s = sum(p) or 1.0
    return [v / s for v in p]

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=['http://localhost:5173', 'http://127.0.0.1:5173'],
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)

@app.post('/predict')
def predict(inp: PredictIn):
    text = inp.text.strip()
    if not text:
        return {'predicted_label': None, 'probabilities': {}}
    X = vectorizer.transform([text])
    p = _predict_proba(model, X)
    labels = classes or [str(i) for i in range(len(p))]
    p = _apply_rules(text, labels, p)
    dist = {labels[i]: float(p[i]) for i in range(len(p))}
    best_idx = max(range(len(p)), key=lambda i: p[i])
    best_label = labels[best_idx]
    return {'predicted_label': best_label, 'probabilities': dist}

@app.get('/metrics')
def metrics():
    path = base / 'metrics.json'
    if not path.exists():
        return {}
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

@app.post('/predict_all')
def predict_all(inp: PredictIn):
    text = inp.text.strip()
    if not text:
        return {'models': {}, 'final': {'predicted_label': None, 'probabilities': {}}}
    X = vectorizer.transform([text])
    labels = classes
    if not labels:
        labels = []
        p = _predict_proba(model, X)
        labels = [str(i) for i in range(len(p))]
    out = {}
    lr_p = _apply_rules(text, labels, _predict_proba(model, X))
    out['LR'] = {
        'available': True,
        'predicted_label': labels[int(max(range(len(lr_p)), key=lambda i: lr_p[i]))],
        'probabilities': {labels[i]: float(lr_p[i]) for i in range(len(labels))}
    }
    if nb_model is not None:
        nb_p = _apply_rules(text, labels, _predict_proba(nb_model, X))
        out['NB'] = {
            'available': True,
            'predicted_label': labels[int(max(range(len(nb_p)), key=lambda i: nb_p[i]))],
            'probabilities': {labels[i]: float(nb_p[i]) for i in range(len(labels))}
        }
    else:
        out['NB'] = {'available': False}
    if svm_model is not None:
        svm_p = _apply_rules(text, labels, _predict_proba(svm_model, X))
        out['SVM'] = {
            'available': True,
            'predicted_label': labels[int(max(range(len(svm_p)), key=lambda i: svm_p[i]))],
            'probabilities': {labels[i]: float(svm_p[i]) for i in range(len(labels))}
        }
    else:
        out['SVM'] = {'available': False}
    weights = {}
    try:
        m = metrics()
        for k in ['LR','NB','SVM']:
            v = (((m or {}).get('results', {}) or {}).get(k, {}) or {}).get('macro', {})
            w = float(v.get('f1', 0.0)) or 0.0
            if w <= 0.0:
                w = 0.0
            weights[k] = w
    except Exception:
        weights = {'LR': 1.0, 'NB': 1.0, 'SVM': 1.0}
    ens = [0.0 for _ in labels]
    for i, l in enumerate(labels):
        v = 0.0
        if out.get('LR', {}).get('available'):
            v += weights.get('LR', 1.0) * lr_p[i]
        if out.get('NB', {}).get('available'):
            v += weights.get('NB', 1.0) * out['NB']['probabilities'][l]
        if out.get('SVM', {}).get('available'):
            v += weights.get('SVM', 1.0) * out['SVM']['probabilities'][l]
        ens[i] = v
    s = sum(ens) or 1.0
    ens = [v / s for v in ens]
    best_idx = int(max(range(len(ens)), key=lambda i: ens[i]))
    final = {'predicted_label': labels[best_idx], 'probabilities': {labels[i]: float(ens[i]) for i in range(len(labels))}}
    return {'models': out, 'final': final}