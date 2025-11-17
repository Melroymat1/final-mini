from pathlib import Path
import csv
import json
import pickle
try:
    import joblib
except Exception:
    joblib = None

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelBinarizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score

base = Path(__file__).parent

def _save(obj, path: Path):
    if joblib is not None:
        try:
            joblib.dump(obj, path)
            return
        except Exception:
            pass
    with open(path, 'wb') as f:
        pickle.dump(obj, f)

def load_clean_dataset():
    path = base / 'emotions_clean.csv'
    if not path.exists():
        path = base / 'emotions.csv'
    texts, labels = [], []
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            t = (row.get('text') or '').strip()
            y = (row.get('label') or '').strip()
            if not t or not y:
                continue
            texts.append(t)
            labels.append(y)
    return texts, labels

def main():
    texts, labels = load_clean_dataset()
    assert len(texts) > 0, 'No data found'

    lb_path = base / 'label_binarizer.pkl'
    classes = None
    if lb_path.exists():
        try:
            with open(lb_path, 'rb') as f:
                lb = pickle.load(f)
            classes = list(getattr(lb, 'classes_', []))
        except Exception:
            lb = None
            classes = None
    if not classes:
        lb = LabelBinarizer()
        lb.fit(labels)
        classes = list(lb.classes_)
        _save(lb, lb_path)
    else:
        keep = [(t, y) for t, y in zip(texts, labels) if y in classes]
        if keep:
            texts, labels = zip(*keep)
            texts, labels = list(texts), list(labels)

    X_train, X_test, y_train, y_test = train_test_split(texts, labels, test_size=0.2, random_state=42, stratify=labels)

    vectorizer = TfidfVectorizer(lowercase=True, stop_words='english', ngram_range=(1,2), min_df=2, max_df=0.8, sublinear_tf=True)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    _save(vectorizer, base / 'vectorizer.pkl')

    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y_train_idx = [cls_to_idx[y] for y in y_train]
    y_test_idx = [cls_to_idx[y] for y in y_test]

    lr = LogisticRegression(max_iter=2000, solver='liblinear', class_weight='balanced')
    lr.fit(X_train_vec, y_train_idx)
    _save(lr, base / 'best_model.pkl')

    nb = MultinomialNB()
    nb.fit(X_train_vec, y_train_idx)
    _save(nb, base / 'nb_model.pkl')

    svm = LinearSVC(class_weight='balanced')
    svm.fit(X_train_vec, y_train_idx)
    _save(svm, base / 'svm_model.pkl')

    def metrics_for(model, name):
        y_pred = model.predict(X_test_vec)
        rep = classification_report(y_test_idx, y_pred, output_dict=True, zero_division=0)
        per_emotion = {}
        for i, c in enumerate(classes):
            if str(i) in rep:
                per_emotion[c] = {
                    'precision': rep[str(i)]['precision'],
                    'recall': rep[str(i)]['recall'],
                    'f1': rep[str(i)]['f1-score'],
                }
        return {
            'per_emotion': per_emotion,
            'micro': {
                'precision': precision_score(y_test_idx, y_pred, average='micro', zero_division=0),
                'recall': recall_score(y_test_idx, y_pred, average='micro', zero_division=0),
                'f1': f1_score(y_test_idx, y_pred, average='micro', zero_division=0),
            },
            'macro': {
                'precision': precision_score(y_test_idx, y_pred, average='macro', zero_division=0),
                'recall': recall_score(y_test_idx, y_pred, average='macro', zero_division=0),
                'f1': f1_score(y_test_idx, y_pred, average='macro', zero_division=0),
            },
        }

    metrics = {
        'best_model': 'LR',
        'results': {
            'LR': metrics_for(lr, 'LR'),
            'NB': metrics_for(nb, 'NB'),
            'SVM': metrics_for(svm, 'SVM'),
        }
    }
    with open(base / 'metrics.json', 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)
    print('Training complete. Metrics written to', base / 'metrics.json')

if __name__ == '__main__':
    main()