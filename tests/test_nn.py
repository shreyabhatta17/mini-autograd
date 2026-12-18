from nanograd.nn import MLP


def test_parameter_count():
    model = MLP(3, [4, 2])
    assert len(model.parameters()) == (3 * 4 + 4) + (4 * 2 + 2)


def test_backward_and_zero_grad():
    model = MLP(2, [3, 1])
    output = model([1.0, -2.0])
    output.backward()
    assert any(p.grad != 0 for p in model.parameters())
    model.zero_grad()
    assert all(p.grad == 0 for p in model.parameters())
