# mini-autograd

A compact educational autodiff project with a scalar computation graph and a NumPy tensor engine. The scalar engine is inspired by Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd).

## Install

Python 3.12 is supported. Install the small runtime dependencies with `python -m pip install numpy matplotlib scikit-learn pytest`. PyTorch is optional and is not required by the examples.

## Project structure

* `nanograd/engine.py`: scalar `Value` graph and reverse-mode differentiation.
* `nanograd/nn.py`: scalar `Module`, `Neuron`, `Layer`, and `MLP`.
* `nanograd/tensor.py`: NumPy tensor operations and gradients.
* `nanograd/layers.py`, `nanograd/optim.py`: batch layers, stable classification loss, SGD, and Adam.
* `tests/`: scalar, tensor numerical-gradient, and optional PyTorch checks.
* `examples/`: runnable training scripts; `results/` contains generated plots.

## Usage

```powershell
python -m pytest -v
python examples/train_moons.py
python examples/train_mnist.py
```

The moons example creates its data with NumPy and saves `results/moons.png`. The classifier example uses scikit-learn's small 8×8 digits dataset, padded to 784 inputs, to avoid a large dataset download; it saves `results/mnist_loss.png` and `results/optimizer_comparison.png`.

## Measured results

These values were measured in this repository with the commands above. Moons accuracy is training-set accuracy after 80 epochs. The digits split is stratified, 25% test, seed 11, trained for five epochs.

| Example | Metric | Measured value |
|---|---|---:|
| Two moons | Final MSE | 0.3260 |
| Two moons | Training accuracy | 0.892 |
| Digits, SGD with momentum | Test accuracy | 0.9533 |
| Digits, Adam | Test accuracy | 0.9556 |

Plots: [`results/moons.png`](results/moons.png), [`results/mnist_loss.png`](results/mnist_loss.png), [`results/optimizer_comparison.png`](results/optimizer_comparison.png).

## How it works

Every result stores references to its input nodes and a local backward function. Calling `backward()` visits the graph in topological order, then propagates derivatives from outputs to inputs. Gradients accumulate with `+=`, which handles values reused along multiple paths.

The tensor engine follows the same reverse-mode approach with NumPy arrays. When an operation broadcasts an input, `unbroadcast` sums gradient axes that were added or expanded, restoring the original input shape. For example, the gradient of `(3,4) + (4,)` sums over the three rows before reaching the length-four input.

Cross-entropy subtracts each row's maximum logit before calculating log-sum-exp, avoiding overflow for large logits.

## Limitations

This is educational code rather than a production framework. The scalar engine is slow for batches; the tensor engine supports a focused set of dense operations, assumes classification targets are integer class IDs, and does not provide device acceleration, graph compilation, or broad shape/error validation. The MNIST-named demo currently uses the compact digits fallback rather than downloading the full MNIST dataset.
