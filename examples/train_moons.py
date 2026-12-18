"""Train a small scalar MLP on a NumPy-generated two-moons problem."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nanograd.nn import MLP


def make_moons(n=120, noise=0.12, seed=7):
    rng = np.random.default_rng(seed)
    half = n // 2
    a = np.linspace(0, np.pi, half)
    x0 = np.c_[np.cos(a), np.sin(a)] + rng.normal(0, noise, (half, 2))
    b = np.linspace(0, np.pi, n-half)
    x1 = np.c_[1-np.cos(b), 0.5-np.sin(b)] + rng.normal(0, noise, (n-half, 2))
    return np.vstack([x0, x1]), np.r_[-np.ones(half), np.ones(n-half)]


def main():
    x, y = make_moons()
    model = MLP(2, [8, 1])
    lr = 0.03
    for epoch in range(80):
        outputs = [model(row.tolist()) for row in x]
        loss = sum((out - float(label)) ** 2 for out, label in zip(outputs, y)) / len(y)
        model.zero_grad()
        loss.backward()
        for p in model.parameters():
            p.data -= lr * p.grad
        if epoch % 20 == 0 or epoch == 79:
            acc = np.mean([np.sign(o.data) == label for o, label in zip(outputs, y)])
            print(f"epoch={epoch:03d} loss={loss.data:.4f} accuracy={acc:.3f}")
    xx, yy = np.meshgrid(np.linspace(x[:, 0].min()-0.4, x[:, 0].max()+0.4, 100),
                         np.linspace(x[:, 1].min()-0.4, x[:, 1].max()+0.4, 100))
    zz = np.array([model([float(a), float(b)]).data for a, b in zip(xx.ravel(), yy.ravel())]).reshape(xx.shape)
    os.makedirs("results", exist_ok=True)
    plt.contourf(xx, yy, zz, levels=[-10, 0, 10], alpha=.35, cmap="coolwarm")
    plt.scatter(x[:, 0], x[:, 1], c=y, cmap="coolwarm", edgecolors="k")
    plt.savefig("results/moons.png", dpi=130, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
