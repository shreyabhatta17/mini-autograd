from nanograd.engine import Value

a = Value(2.0); b = Value(-3.0); c = Value(10.0)
L = a * b + c
L.backward()
print(a.grad, b.grad, c.grad)    # expect: -3.0 2.0 1.0

x = Value(3.0)
y = x * x + x
y.backward()
print(x.grad)                    # expect: 7.0

x = Value(-2.0)
y = (x * 3 + 1) ** 2 / 4
y.backward()
print(x.grad)                    # expect: -7.5