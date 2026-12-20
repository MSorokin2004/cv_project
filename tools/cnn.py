"""Маленькая свёрточная сеть на NumPy. Вход — массив N × 24 × 24."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def patches(x):
    # 24 → 20 после свёртки 5×5. Сгруппируем соседние ответы для pooling.
    windows = sliding_window_view(x, (5, 5), axis=(1, 2))
    blocks = windows.reshape(len(x), 10, 2, 10, 2, 25)
    return blocks.transpose(0, 1, 3, 2, 4, 5).reshape(len(x), 100, 4, 25)


def init(n_classes, rng):
    def weight(n, m):
        return rng.normal(0, np.sqrt(2/n), (n, m)).astype('f')
    return [weight(25, 12), np.zeros(12, 'f'),
            weight(1200, n_classes), np.zeros(n_classes, 'f')]


def forward(blocks, params):
    kernel, bias, linear, offset = params
    z = (blocks.reshape(-1, 25) @ kernel + bias).reshape(len(blocks), 100, 4, 12)
    pooled = np.maximum(0, z.max(axis=2)).reshape(len(z), -1)
    logits = pooled @ linear + offset
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True), pooled, z


def backward(blocks, y, params, cache):
    probs, pooled, z = cache
    delta = probs.copy()
    delta[np.arange(len(y)), y] -= 1
    delta /= len(y)
    # Градиент проходит только через положительный максимум каждого блока.
    grad = (delta @ params[2].T) * (pooled > 0)
    dz = np.zeros_like(z)
    np.put_along_axis(dz, z.argmax(axis=2, keepdims=True),
                      grad.reshape(len(y), 100, 1, 12), axis=2)
    flat = dz.reshape(-1, 12)
    return [blocks.reshape(-1, 25).T @ flat, flat.sum(axis=0),
            pooled.T @ delta, delta.sum(axis=0)]


def predict(x, params):
    return np.vstack([forward(patches(x[i:i+64]), params)[0]
                      for i in range(0, len(x), 64)])


def metrics(x, y, params):
    p = predict(x, params)
    return (float(-np.log(p[np.arange(len(y)), y].clip(1e-12)).mean()),
            float((p.argmax(axis=1) == y).mean()))


def train(x, y, val, target, classes, epochs=20):
    rng = np.random.default_rng(42)
    params = init(classes, rng)
    first, second = [[np.zeros_like(p) for p in params] for _ in range(2)]
    history, best_loss, step = [], np.inf, 0
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(y))
        for i in range(0, len(order), 64):
            idx = order[i:i+64]
            blocks = patches(x[idx])
            grads = backward(blocks, y[idx], params, forward(blocks, params))
            step += 1
            for p, g, m, v in zip(params, grads, first, second):
                # Adam с коррекцией смещения начальных моментов.
                m[:] = .9*m + .1*g
                v[:] = .999*v + .001*g*g
                p -= .002 * (m/(1-.9**step)) / (np.sqrt(v/(1-.999**step)) + 1e-8)
        row = (epoch, *metrics(x, y, params), *metrics(val, target, params))
        history.append(row)
        if row[3] < best_loss:
            best_loss, best_epoch = row[3], epoch
            best = [p.copy() for p in params]
    return best, best_epoch, history
