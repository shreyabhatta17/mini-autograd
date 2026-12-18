"""NumPy tensor autograd with broadcast-aware reverse-mode derivatives."""
import numpy as np


def unbroadcast(grad, shape):
    """Sum broadcast dimensions so ``grad`` matches an operand's shape."""
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad.reshape(shape)


class Tensor:
    def __init__(self, data, _children=(), _backward=None):
        self.data = np.asarray(data, dtype=float)
        self.grad = np.zeros_like(self.data)
        self._prev = tuple(_children)
        self._backward = _backward or (lambda: None)

    @property
    def shape(self): return self.data.shape
    def __repr__(self): return f"Tensor(data={self.data!r}, grad={self.grad!r})"

    def _binary(self, other, op):
        other = other if isinstance(other, Tensor) else Tensor(other)
        a, b = self.data, other.data
        if op == "+": data, ga, gb = a+b, lambda g:g, lambda g:g
        elif op == "-": data, ga, gb = a-b, lambda g:g, lambda g:-g
        elif op == "*": data, ga, gb = a*b, lambda g:g*b, lambda g:g*a
        else: data, ga, gb = a/b, lambda g:g/b, lambda g:-g*a/(b*b)
        out = Tensor(data, (self, other))
        def back():
            self.grad += unbroadcast(ga(out.grad), self.shape)
            other.grad += unbroadcast(gb(out.grad), other.shape)
        out._backward = back
        return out

    def __add__(self,o): return self._binary(o,"+")
    def __radd__(self,o): return self+o
    def __sub__(self,o): return self._binary(o,"-")
    def __rsub__(self,o): return (-self)+o
    def __mul__(self,o): return self._binary(o,"*")
    def __rmul__(self,o): return self*o
    def __truediv__(self,o): return self._binary(o,"/")
    def __rtruediv__(self,o): return Tensor(o)/self
    def __neg__(self): return self * -1

    def __pow__(self, exponent):
        data = self.data ** exponent
        out = Tensor(data, (self,))
        # d(x**p)/dx = p*x**(p-1).
        out._backward = lambda: self.grad.__iadd__(out.grad * exponent * self.data ** (exponent-1))
        return out

    def __matmul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data @ other.data, (self, other))
        # The matrix product adjoints multiply by the opposite operand transpose.
        def back():
            self.grad += out.grad @ np.swapaxes(other.data, -1, -2)
            other.grad += np.swapaxes(self.data, -1, -2) @ out.grad
        out._backward = back
        return out

    def sum(self, axis=None, keepdims=False):
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), (self,))
        # Sum's derivative broadcasts the upstream gradient over reduced axes.
        def back():
            g = out.grad
            if axis is not None and not keepdims:
                axes = (axis,) if isinstance(axis, int) else axis
                for ax in sorted((a % self.data.ndim for a in axes)):
                    g = np.expand_dims(g, ax)
            self.grad += np.broadcast_to(g, self.shape)
        out._backward = back
        return out

    def mean(self, axis=None, keepdims=False):
        count = self.data.size if axis is None else np.prod([self.shape[a] for a in ((axis,) if isinstance(axis,int) else axis)])
        return self.sum(axis, keepdims) / count

    def reshape(self, *shape):
        if len(shape)==1 and isinstance(shape[0], (tuple,list)): shape=tuple(shape[0])
        out=Tensor(self.data.reshape(*shape),(self,))
        # Reshape's derivative restores the original layout.
        out._backward=lambda: self.grad.__iadd__(out.grad.reshape(self.shape))
        return out

    @property
    def T(self): return self.transpose()
    def transpose(self, *axes):
        axes = axes or tuple(reversed(range(self.data.ndim)))
        out=Tensor(self.data.transpose(*axes),(self,)); inverse=np.argsort(axes)
        # Transpose's derivative applies the inverse permutation.
        out._backward=lambda: self.grad.__iadd__(out.grad.transpose(*inverse))
        return out

    def _unary(self, data, derivative):
        out=Tensor(data,(self,)); out._backward=lambda: self.grad.__iadd__(out.grad*derivative)
        return out
    def relu(self): return self._unary(np.maximum(self.data,0),(self.data>0))
    def tanh(self):
        t=np.tanh(self.data); return self._unary(t,1-t*t)
    def exp(self):
        e=np.exp(self.data); return self._unary(e,e)
    def log(self): return self._unary(np.log(self.data),1/self.data)

    def backward(self, grad=None):
        topo=[]; seen=set()
        def visit(node):
            if id(node) not in seen:
                seen.add(id(node))
                for parent in node._prev: visit(parent)
                topo.append(node)
        visit(self)
        self.grad += np.ones_like(self.data) if grad is None else np.asarray(grad,dtype=float)
        for node in reversed(topo): node._backward()
