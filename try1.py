from nanograd.engine import Value

a = Value(2.0)
b = Value(-3.0)
c = Value(10.0)
d = a * b
L = d + c

L.grad = 1.0
L._backward()
d._backward()

print(a.grad, b.grad, c.grad, d.grad)