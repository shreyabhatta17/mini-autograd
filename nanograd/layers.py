"""Vectorized neural-network layers and stable classification loss."""
import numpy as np
from .tensor import Tensor


class Linear:
    def __init__(self, nin, nout, rng=None):
        rng = rng or np.random.default_rng()
        self.weight = Tensor(rng.normal(0, np.sqrt(2/nin), (nin, nout)))
        self.bias = Tensor(np.zeros(nout))
    def __call__(self, x): return x @ self.weight + self.bias
    def parameters(self): return [self.weight, self.bias]


class ReLU:
    def __call__(self, x): return x.relu()
    def parameters(self): return []


class Sequential:
    def __init__(self, *layers): self.layers = list(layers)
    def __call__(self, x):
        for layer in self.layers: x = layer(x)
        return x
    def parameters(self): return [p for layer in self.layers for p in layer.parameters()]


def softmax_cross_entropy(logits, targets):
    """Mean CE from logits using stable log-sum-exp and fused gradient."""
    x = logits.data
    shifted = x - x.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=1, keepdims=True)
    n = x.shape[0]
    loss_data = np.mean(np.log(exp.sum(axis=1)) - shifted[np.arange(n), targets])
    out = Tensor(loss_data, (logits,))
    grad = probs
    grad[np.arange(n), targets] -= 1
    grad /= n
    out._backward = lambda: logits.grad.__iadd__(out.grad * grad)
    return out
