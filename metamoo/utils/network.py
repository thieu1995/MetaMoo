"""Small fully connected networks with explicit RNG, gradients and Adam."""

import numpy as np


class DenseNetwork:
    """ReLU hidden layers and a linear output. Input batches have samples on rows."""

    def __init__(self, widths, rng, lr=0.01):
        if len(widths) < 2 or any(not isinstance(n, (int, np.integer)) or n < 1 for n in widths):
            raise ValueError("Each layer must have a positive integer width")
        if not 0 < lr < np.inf:
            raise ValueError("Invalid learning rate")
        self.params = []
        for a, b in zip(widths, widths[1:]):
            self.params.extend([rng.normal(0, np.sqrt(2 / a), (a, b)), np.zeros(b)])
        self.m = [np.zeros_like(w) for w in self.params]
        self.v = [m.copy() for m in self.m]
        self.lr = lr
        self.steps = 0

    def snapshot(self):
        return [v.copy() for v in self.params]

    def forward(self, x, params=None):
        params = self.params if params is None else params
        values = [np.asarray(x, float)]
        for i in range(0, len(params), 2):
            z = np.dot(values[-1], params[i]) + params[i + 1]
            values.append(np.maximum(0, z) if i + 2 < len(params) else z)
        return values

    def predict(self, x, params=None):
        return self.forward(x, params)[-1]

    def backward(self, values, grad):
        """Gradients of the scalar loss with respect to parameters and inputs."""
        grads = [None] * len(self.params)
        for i in range(len(self.params) - 2, -1, -2):
            layer = i // 2
            grads[i] = np.dot(values[layer].T, grad)
            grads[i + 1] = grad.sum(axis=0)
            grad = np.dot(grad, self.params[i].T)
            if layer:
                grad = grad * (values[layer] > 0)
        return grads, grad

    def update(self, grads):
        self.steps += 1
        alpha = self.lr * np.sqrt(1 - 0.999**self.steps) / (1 - 0.9**self.steps)
        for w, m, v, g in zip(self.params, self.m, self.v, grads):
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g**2
            w -= alpha * m / (np.sqrt(v) + 1e-8)

    def train(self, x, targets, actions=None):
        """Minimize MSE over all outputs or one action per row."""
        values = self.forward(x)
        pred = values[-1]
        if actions is None:
            error = pred - targets
            grad = 2 * error / error.size
        else:
            rows = np.arange(len(x))
            error = pred[rows, actions] - targets
            grad = np.zeros_like(pred)
            grad[rows, actions] = 2 * error / len(rows)
        self.update(self.backward(values, grad)[0])
        return np.mean(error**2)
