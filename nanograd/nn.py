"""Small neural-network building blocks built on scalar :class:`Value`."""
import random

from .engine import Value


class Module:
    """Base class with recursive parameter discovery and gradient clearing."""
    def parameters(self):
        found, seen = [], set()

        def visit(value):
            if isinstance(value, Value):
                if id(value) not in seen:
                    seen.add(id(value))
                    found.append(value)
            elif isinstance(value, Module):
                for item in vars(value).values():
                    visit(item)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    visit(item)

        visit(self)
        return found

    def zero_grad(self):
        for parameter in self.parameters():
            parameter.grad = 0.0


class Neuron(Module):
    def __init__(self, nin, nonlin=True):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(0.0)
        self.nonlin = nonlin

    def __call__(self, x):
        result = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        return result.relu() if self.nonlin else result


class Layer(Module):
    def __init__(self, nin, nout, **kwargs):
        self.neurons = [Neuron(nin, **kwargs) for _ in range(nout)]

    def __call__(self, x):
        out = [neuron(x) for neuron in self.neurons]
        return out[0] if len(out) == 1 else out


class MLP(Module):
    def __init__(self, nin, nouts, **kwargs):
        sizes = [nin] + list(nouts)
        self.layers = [Layer(sizes[i], sizes[i + 1],
                             nonlin=i != len(nouts) - 1 or kwargs.get("nonlin_output", False))
                       for i in range(len(nouts))]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
