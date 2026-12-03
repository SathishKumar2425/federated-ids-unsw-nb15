"""A small fully connected binary classifier with manual back-propagation (numpy).

Parameters live in one flat float32 vector so that federated updates, clipping,
noise and masks are plain vector operations.
"""
from __future__ import annotations

import numpy as np


class MLP:
    def __init__(self, n_in: int, hidden=(64, 32)):
        self.sizes = [n_in, *hidden, 1]
        self.shapes = []
        for a, b in zip(self.sizes[:-1], self.sizes[1:]):
            self.shapes += [(a, b), (b,)]
        self.n_params = int(sum(np.prod(s) for s in self.shapes))

    def init(self, rng) -> np.ndarray:
        parts = []
        for a, b in zip(self.sizes[:-1], self.sizes[1:]):
            parts += [(rng.standard_normal((a, b)) * np.sqrt(2.0 / a)).ravel(), np.zeros(b)]
        return np.concatenate(parts).astype(np.float32)

    def _unpack(self, w):
        out, i = [], 0
        for s in self.shapes:
            n = int(np.prod(s)); out.append(w[i:i + n].reshape(s)); i += n
        return out

    def logits(self, w, x):
        p = self._unpack(w); h = x
        for k in range(0, len(p) - 2, 2):
            h = np.maximum(h @ p[k] + p[k + 1], 0)
        return (h @ p[-2] + p[-1]).ravel()

    def predict_proba(self, w, x):
        z = self.logits(w, x)
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def loss_and_grad(self, w, x, y):
        """Mean binary cross-entropy and its gradient w.r.t. the flat parameters."""
        p = self._unpack(w); acts = [x]; h = x
        for k in range(0, len(p) - 2, 2):
            h = np.maximum(h @ p[k] + p[k + 1], 0); acts.append(h)
        z = (h @ p[-2] + p[-1]).ravel()
        prob = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        loss = float(np.mean(np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))))
        d = ((prob - y) / len(y))[:, None]
        grads = [None] * len(p)
        for k in range(len(p) - 2, -1, -2):
            a = acts[k // 2]
            grads[k] = a.T @ d; grads[k + 1] = d.sum(0)
            if k > 0:
                d = (d @ p[k].T) * (acts[k // 2] > 0)
        return loss, np.concatenate([g.ravel() for g in grads]).astype(np.float32)

    def per_sample_loss(self, w, x, y):
        z = self.logits(w, x)
        return np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))


def local_sgd(model: MLP, w0, x, y, epochs: int, lr: float, batch: int, rng):
    """Mini-batch SGD from the global weights; returns the new weights."""
    w = w0.copy(); n = len(y)
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            b = order[s:s + batch]
            _, g = model.loss_and_grad(w, x[b], y[b])
            w -= lr * g
    return w
