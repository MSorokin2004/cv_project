"""Запуск из корня проекта через python -m tools.experiment."""
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from skimage.feature import hog
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from . import cnn

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports'
PARTS = ('train', 'validation', 'test')


def save(name, headers, rows):
    with (OUT/name).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows)


def load():
    with (ROOT/'data/labels/labels.csv').open(encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    labels = sorted({r['label'] for r in rows})
    groups, pixels, parts = {}, {}, {}
    for part in PARTS:
        values, targets, names = [], [], []
        for r in rows:
            if r['split'] != part:
                continue
            assert groups.setdefault(r['group_id'], part) == part
            with Image.open(ROOT/r['path']) as im:
                assert not im.getexif()
                assert pixels.setdefault(im.tobytes(), part) == part
                values.append(1 - np.asarray(im.convert('L').resize((24, 24), Image.Resampling.LANCZOS),
                                             dtype='f') / 255)
            targets.append(labels.index(r['label']))
            names.append(r['path'])
        parts[part] = np.stack(values), np.array(targets), names
    assert sum(len(y) for _, y, _ in parts.values()) == len(rows)
    assert len(set(parts['train'][1])) == len(labels)
    return labels, parts


def describe(x):
    return np.stack([hog(im, orientations=9, pixels_per_cell=(6, 6),
                         cells_per_block=(2, 2), block_norm='L2-Hys') for im in x])


def score(y, pred):
    return dict(accuracy=float(accuracy_score(y, pred)),
                macro_f1=float(f1_score(y, pred, labels=np.unique(y), average='macro', zero_division=0)),
                correct=int((y == pred).sum()))


@threadpool_limits.wrap(limits=1)
def run():
    OUT.mkdir(exist_ok=True)
    labels, parts = load()
    x, y, _ = parts['train']
    v, vy, _ = parts['validation']
    t, ty, paths = parts['test']
    majority = int(np.bincount(y).argmax())
    start = perf_counter()
    hx, hv = describe(x), describe(v)
    trials = {}
    for c in (.01, .1, 1.):
        model = LinearSVC(C=c, random_state=42, max_iter=5000).fit(hx, y)
        trials[c] = (score(vy, model.predict(hv))['macro_f1'], model)
    selected = max(trials, key=lambda c: trials[c][0])
    svm = trials[selected][1]
    svm_time = perf_counter() - start
    start = perf_counter()
    weights, epoch, history = cnn.train(x, y, v, vy, len(labels))
    cnn_time = perf_counter() - start
    save('curves.csv', ['epoch','train_loss','train_acc','val_loss','val_acc'], history)
    np.savez_compressed(OUT/'cnn.npz', *weights, labels=labels)
    # Обе модели и параметры зафиксированы до первого расчёта на test.
    start = perf_counter()
    classic = svm.predict(describe(t))
    svm_ms = (perf_counter()-start)*1000
    start = perf_counter()
    neural = cnn.predict(t, weights).argmax(1)
    cnn_ms = (perf_counter()-start)*1000
    result = dict(majority=labels[majority], baseline=score(ty, np.full_like(ty, majority)),
                  validation={c:s[0] for c,s in trials.items()}, C=selected, epoch=epoch,
                  svm=dict(**score(ty, classic), seconds=svm_time, test_ms=svm_ms),
                  cnn=dict(**score(ty, neural), seconds=cnn_time, test_ms=cnn_ms))
    save('predictions.csv', ['path','true','svm','cnn'],
         [(p, labels[a], labels[b], labels[c]) for p,a,b,c in zip(paths,ty,classic,neural)])
    (OUT/'metrics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return result


if __name__ == '__main__':
    print(run())
