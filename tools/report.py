"""Графики и поклассовый отчёт по сохранённому запуску."""
import csv
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
from PIL import Image
from .experiment import ROOT
from .experiment import OUT, save, load


def report():
    labels, parts = load()
    history = np.genfromtxt(OUT/'curves.csv', names=True, delimiter=',')
    result = json.loads((OUT/'metrics.json').read_text(encoding='utf-8'))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout='constrained')
    for ax, metric, title in zip(axes, ['loss','acc'], ['Кросс-энтропия', 'Доля верных ответов']):
        for part, name, color in [('train','Макет','#00766c'), ('val','Другие шрифты','#b3481a')]:
            ax.plot(history['epoch'], history[part+'_'+metric], label=name, color=color, lw=2)
        ax.axvline(result['epoch'], ls=':', c='black', label='Выбранная эпоха')
        ax.set(title=title, xlabel='Эпоха', xticks=[1,5,10,15,20])
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y', alpha=.2)
    axes[0].legend(frameon=False)
    fig.savefig(OUT/'learning.png', dpi=150)
    plt.close(fig)
    with (OUT/'predictions.csv').open(encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    true = [r['true'] for r in rows]
    table = []
    _, targets, paths = parts['test']
    assert [r['path'] for r in rows] == paths
    assert true == [labels[i] for i in targets]
    save('lr5.csv', ['path', 'y_true', 'y_pred'],
         [(r['path'], r['true'], r['svm']) for r in rows])
    for model in ['baseline', 'svm', 'cnn']:
        guesses = [r.get(model, result['majority']) for r in rows]
        matrix = confusion_matrix(true, guesses, labels=labels)
        assert matrix.sum() == len(rows)
        assert matrix.trace() == result[model]['correct']
        save(f'confusion_{model}.csv', ['true/pred', *labels],
             [[label, *line] for label, line in zip(labels, matrix)])
        report_dict = classification_report(true, guesses, labels=labels,
                                            output_dict=True, zero_division=0)
        for label in labels:
            stats = report_dict[label]
            table.append([model, label, *[stats[k] for k in ('precision','recall','f1-score','support')]])
    save('classes.csv',['model','label','precision','recall','f1','support'],table)
    errors = [r for r in rows if any(r[m] != r['true'] for m in ('svm', 'cnn'))]
    controls = [next(r for r in rows if r['true'] == c and r not in errors)
                for c in ('И', 'С', 'Б', 'Ӧ', '★')]
    samples = errors + controls
    fig, axes = plt.subplots((len(samples)+4)//5, 5, figsize=(10, 9), layout='constrained')
    fig.suptitle('Метка  /  SVM  /  CNN     •     Последние пять фишек распознаны верно')
    for ax in axes.flat:
        ax.axis('off')
    for ax, row in zip(axes.flat, samples):
        with Image.open(ROOT / row['path']) as im:
            ax.imshow(np.asarray(im), cmap='gray', vmin=0, vmax=255)
        ax.set_title('  /  '.join(row[k] for k in ('true','svm','cnn')),
                     color='#a54022' if row in errors else '#00766c')
        ax.text(.5, -.04, Path(row['path']).stem, transform=ax.transAxes,
                ha='center', va='top', fontsize=9)
    fig.savefig(OUT/'examples.png', dpi=140)
    plt.close(fig)
    examples = []
    for label in labels:
        examples.append([label, *[int((y==labels.index(label)).sum()) for _,y,_ in parts.values()]])
    save('counts.csv',['label',*parts], examples)


if __name__ == '__main__':
    report()
