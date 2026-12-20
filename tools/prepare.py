"""Экспорт из сохранённых массивов проекта. Передайте путь к исходному каталогу data."""
import csv
from pathlib import Path
import sys
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def export(source):
    rows = []
    def add(image, label, group, part, prefix):
        name = f'data/raw/{prefix}_{len(rows):04d}.png'
        Image.fromarray(image).save(ROOT/name)
        rows.append((name, label, group, part))

    with np.load(source/'design_tiles.npz') as d:
        alphabet = d['classes'].tolist()
        for im, idx in zip(d['train_images'], d['train_labels']):
            add(im, alphabet[idx], f'design_{idx:02d}', 'train', 'design')
    with np.load(source/'validation.npz') as d:
        for im, idx, font in zip(d['images'], d['labels'], d['fonts']):
            if alphabet[idx] != 'Ё':
                add(im, alphabet[idx], font, 'validation', 'font')
    with np.load(source/'real_tiles.npz') as d:
        for im, letter in zip(d['images'], d['labels']):
            if letter != '-':
                add(im, letter, 'session_01', 'test', 'photo')
    with (ROOT/'data/labels/labels.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['path','label','group_id','split'])
        writer.writerows(rows)


if __name__ == '__main__':
    export(Path(sys.argv[1]))
