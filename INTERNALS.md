# NanoNet internals

A walkthrough of the non-obvious parts. If you've used PyTorch and wondered what's actually under the hood, this is for you.

## 1. The Tensor

Four fields. That's the whole data structure.

```python
class Tensor:
    data: np.ndarray         # the values
    grad: np.ndarray | None  # ∂loss/∂self, accumulated across the backward pass
    _backward: Callable      # closure that pushes grad to parents
    _prev: tuple[Tensor]     # parent tensors in the DAG
```

Everything else (`requires_grad`, the op name for debugging) is bookkeeping. The interesting state is just those four.

## 2. Building the graph

Every op constructs a new `Tensor` whose `_backward` is a closure capturing its inputs. Here's `__mul__` annotated:

```python
def __mul__(self, other):
    other = self._ensure_tensor(other)
    out = Tensor(
        self.data * other.data,
        requires_grad=self.requires_grad or other.requires_grad,
        _children=(self, other),     # ← parents recorded here
        _op="mul",
    )

    def _backward():                  # ← closure
        if out.grad is None: return
        if self.requires_grad:
            self._accumulate(_unbroadcast(other.data * out.grad, self.shape))
        if other.requires_grad:
            other._accumulate(_unbroadcast(self.data * out.grad, other.shape))

    out._backward = _backward
    return out
```

The closure has captured `self`, `other`, and `out` by reference. Python's closure semantics give us a free, distributed graph representation — no central `Tape`, no `GradientTape` context manager. Every node carries its own gradient logic.

## 3. The backward pass

`loss.backward()` does three things:

```python
def backward(self, grad=None):
    if grad is None:
        grad = np.ones_like(self.data)   # seed: ∂loss/∂loss = 1
    self.grad = grad if self.grad is None else self.grad + grad

    topo, visited = [], set()
    def build(v):
        if id(v) in visited: return
        visited.add(id(v))
        for p in v._prev: build(p)
        topo.append(v)
    build(self)

    for node in reversed(topo):
        node._backward()
```

**Why topological sort?** Consider this graph:

```
    a ──► c ──┐
    │         ├──► loss
    └──► d ───┘
```

If we started backprop at `loss` and naively recursed depth-first, we might call `a._backward()` before `d._backward()` had finished accumulating into `a.grad`. The result would be a partial gradient.

A topological sort guarantees: **before we process node X, every descendant of X has already been processed.** So by the time we call `a._backward()`, both `c` and `d` have pushed their contributions into `a.grad`, and `a` carries the complete `∂loss/∂a`.

The DFS appends each node *after* visiting its parents. Since we walk parent edges (`_prev`), reversing the resulting list gives loss-first order — exactly what we want.

## 4. The broadcasting trick

NumPy lets you write `(N, 4) + (4,)`. The forward pass works because NumPy implicitly stretches the `(4,)` array. But what's the gradient w.r.t. the `(4,)` parent?

If `c = a + b` with `a.shape = (N, 4)` and `b.shape = (4,)`, then `out.grad` will be shape `(N, 4)` (matching the output). For `a` we just pass it through. For `b` we need to **sum out the axes that were broadcast**:

```python
def _unbroadcast(grad, shape):
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, dim in enumerate(shape):
        if dim == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad.reshape(shape)
```

This is called from every binary op (`+`, `*`, `@`, ...) and it's the difference between "works on scalars" and "works on real networks." PyTorch's `expand_grad` does exactly this.

## 5. Numerically stable cross-entropy

The naive form is `loss = -log(softmax(logits)[target])`. With logits like `[1000, 1001, 1002]`, `exp(1002)` overflows immediately.

Fix: subtract the max before exponentiating. This is the **log-sum-exp trick**:

```
log_softmax(x)[i] = x[i] - log(sum(exp(x[j])))
                  = (x[i] - m) - log(sum(exp(x[j] - m)))      where m = max(x)
```

The two forms are mathematically identical, but the second never has an exponent larger than 0, so it can't overflow. NanoNet's `CrossEntropyLoss` is implemented this way using only autograd-tracked ops — no special-case backward needed because `exp`, `log`, `sum`, and `-` all have closures.

## 6. Adam's bias correction (the part most blog posts skip)

Adam tracks two moving averages of the gradient:

```
m_t = β₁·m_{t-1} + (1-β₁)·g_t           # first moment
v_t = β₂·v_{t-1} + (1-β₂)·g_t²          # second moment
```

Both are initialized to zero. Problem: at `t=1`, `m_1 = (1-β₁)·g_1`, which is much smaller than `g_1` itself (because `1-β₁ = 0.1`). Early steps would be artificially tiny.

Fix:

```
m̂_t = m_t / (1 - β₁ᵗ)
v̂_t = v_t / (1 - β₂ᵗ)
```

At `t=1`, `1 - β₁ = 0.1`, so we divide `m_1` by `0.1` and recover `g_1`. As `t → ∞`, the denominator approaches 1 and the correction fades out. This is why Adam works well from step 1 — without it you'd need a learning-rate warmup.

The update is then `param -= lr · m̂_t / (√v̂_t + ε)`.

## 7. Why no global state

Some autograd designs (early TensorFlow, some teaching examples) use a global `Tape` object. Every op appends itself to the tape; `backward()` walks the tape.

NanoNet uses closures instead. Three benefits:

1. **No threading hazards.** A global tape means concurrent forward passes corrupt each other.
2. **Garbage collection just works.** When a `Tensor` goes out of scope, its closure goes with it. With a global tape you have to manually clear it or risk memory leaks during eval.
3. **The graph is the data.** You can hold onto a `Tensor` and call `.backward()` whenever you want. Different parts of a program can build disjoint graphs that don't interact.

The cost is a small per-op allocation (the closure object), which is invisible compared to the matmul itself.

## 8. What's missing (deliberately)

To stay under 1000 lines:

- **No GPU.** This is NumPy. Everything is CPU float64.
- **No convolutions.** Pure MLPs.
- **No higher-order gradients.** `backward()` doesn't track its own ops, so you can't do `grad(grad(...))`.
- **No graph optimizations.** Every op allocates. PyTorch fuses kernels; we don't.
- **No `__slots__` micro-optimization beyond `Tensor` itself.**

These are all valuable in a real framework. They're also all orthogonal to *understanding* how autograd works, which is the point of this project.

If you've read this far: thanks. The whole thing is ~900 lines. Go read [`tensor.py`](nanonet/tensor.py) — it'll take you 15 minutes and you'll understand backprop better than 90% of people who use PyTorch daily.
