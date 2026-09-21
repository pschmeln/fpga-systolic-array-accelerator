#!/usr/bin/env python3
"""
train_mlp.py -- train the float32 MNIST MLP that the accelerator will run.

Project : FPGA Systolic-Array AI Accelerator
Phase   : 1, Track B, step 4

THE NETWORK
-----------
    784  ->  64  (ReLU)  ->  10  (softmax)

Two matrix multiplies and a ReLU. That is deliberately the smallest thing that
is still a real classifier, because every design choice here is driven by the
HARDWARE, not by chasing accuracy:

  * 784 = 98 x 8  and  64 = 8 x 8  are exact multiples of the 8x8 array, so
    layer 1 tiles perfectly with no partial tiles to special-case. The 10
    outputs are padded to 16 (2 tiles) and the 6 spare columns discarded.
  * ReLU is a single comparator in hardware (`y < 0 ? 0 : y`) -- no exponentials,
    no lookup tables.
  * No batch-norm, no dropout at inference: both would add float arithmetic
    between the layers, which is exactly what an int8 datapath is trying to
    avoid. (Batch-norm CAN be folded into the preceding weights offline, and
    that is a good Phase 5 topic, but not having it is simpler.)

WHY PURE NUMPY AND NOT PYTORCH
------------------------------
  1. Every number in this project -- training, quantization, the golden model,
     the RTL testbench -- then lives in ONE numerical universe. When the Verilog
     and the reference disagree, there is no "is it a framework casting rule?"
     ambiguity to chase down.
  2. No heavy dependency. Later phases run this code on the PYNQ board's ARM
     core, where installing PyTorch is slow and pointless.
  3. Every line of the backward pass is explicit and inspectable, which is
     not true of `loss.backward()`.

(If you ever want the PyTorch version, the weights saved here are plain arrays
and load straight into an nn.Linear.)

USAGE
    python train_mlp.py                 # train and save artifacts/mlp_float32.npz
    python train_mlp.py --epochs 40     # train longer
"""

from __future__ import annotations

import argparse
import pathlib
import time

import numpy as np

from data import load_mnist

ART = pathlib.Path(__file__).resolve().parent / "artifacts"

IN_DIM, HID_DIM, OUT_DIM = 784, 64, 10


# =============================================================================
# forward / backward, written out by hand
# =============================================================================
def relu(x):
    return np.maximum(x, 0.0)


def softmax_crossentropy(logits: np.ndarray, y: np.ndarray):
    """Return (mean loss, dL/dlogits).

    The max-subtraction is not optional: exp(z) overflows float32 around z=88,
    and logits routinely exceed that during training. Subtracting the row max
    leaves softmax mathematically unchanged but numerically safe.
    """
    z = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(z)
    probs = exp / exp.sum(axis=1, keepdims=True)
    n = logits.shape[0]
    loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
    # The famous simplification: for softmax + cross-entropy together,
    # dL/dlogits is just (probs - onehot) / n.
    grad = probs.copy()
    grad[np.arange(n), y] -= 1.0
    grad /= n
    return loss, grad


class MLP:
    def __init__(self, seed: int = 20260920):
        rng = np.random.default_rng(seed)
        # He (Kaiming) initialisation: std = sqrt(2/fan_in). The factor of 2
        # compensates for ReLU zeroing half the activations; with plain 1/fan_in
        # the signal shrinks layer by layer and deep nets stop training.
        self.W1 = (rng.standard_normal((IN_DIM, HID_DIM)) *
                   np.sqrt(2.0 / IN_DIM)).astype(np.float32)
        self.b1 = np.zeros(HID_DIM, dtype=np.float32)
        self.W2 = (rng.standard_normal((HID_DIM, OUT_DIM)) *
                   np.sqrt(2.0 / HID_DIM)).astype(np.float32)
        self.b2 = np.zeros(OUT_DIM, dtype=np.float32)
        self._vel = {k: np.zeros_like(v) for k, v in self.params().items()}

    def params(self):
        return {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2}

    def forward(self, x):
        z1 = x @ self.W1 + self.b1
        a1 = relu(z1)
        z2 = a1 @ self.W2 + self.b2
        return z1, a1, z2

    def backward(self, x, z1, a1, dz2):
        dW2 = a1.T @ dz2
        db2 = dz2.sum(axis=0)
        da1 = dz2 @ self.W2.T
        dz1 = da1 * (z1 > 0)          # ReLU derivative: 1 where input was > 0
        dW1 = x.T @ dz1
        db1 = dz1.sum(axis=0)
        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

    def sgd_step(self, grads, lr: float, momentum: float, weight_decay: float):
        for name, p in self.params().items():
            g = grads[name]
            # L2 weight decay on the matrices only (never on biases). Besides
            # the usual regularisation, it keeps the weight distribution tight,
            # which directly improves int8 quantization: the quantization step
            # is max|w|/127, so a single large outlier coarsens EVERY weight in
            # that channel.
            if weight_decay and name.startswith("W"):
                g = g + weight_decay * p
            v = self._vel[name]
            v *= momentum
            v -= lr * g
            p += v

    def predict(self, x, batch: int = 1000):
        out = np.empty(x.shape[0], dtype=np.int64)
        for i in range(0, x.shape[0], batch):
            out[i:i + batch] = self.forward(x[i:i + batch])[2].argmax(axis=1)
        return out


def accuracy(model: MLP, x, y) -> float:
    return float((model.predict(x) == y).mean())


# =============================================================================
def train(epochs=30, batch=128, lr=0.2, momentum=0.9, weight_decay=1e-4,
          seed=20260920, verbose=True):
    tx, ty, ex, ey = load_mnist()
    model = MLP(seed)
    rng = np.random.default_rng(seed + 1)
    n = tx.shape[0]
    steps = n // batch
    best = 0.0
    t0 = time.time()

    for ep in range(epochs):
        # Cosine decay: a high early rate explores, a low late rate settles into
        # a flat minimum -- and flat minima quantize better, because rounding
        # the weights to int8 is itself a small perturbation.
        cur_lr = lr * 0.5 * (1 + np.cos(np.pi * ep / epochs))
        perm = rng.permutation(n)
        run_loss = 0.0
        for s in range(steps):
            idx = perm[s * batch:(s + 1) * batch]
            xb, yb = tx[idx], ty[idx]
            z1, a1, z2 = model.forward(xb)
            loss, dz2 = softmax_crossentropy(z2, yb)
            grads = model.backward(xb, z1, a1, dz2)
            model.sgd_step(grads, cur_lr, momentum, weight_decay)
            run_loss += loss
        acc = accuracy(model, ex, ey)
        best = max(best, acc)
        if verbose and (ep % 5 == 0 or ep == epochs - 1):
            print(f"  epoch {ep+1:3d}/{epochs}  lr {cur_lr:.4f}  "
                  f"loss {run_loss/steps:.4f}  test acc {acc*100:.2f}%")

    train_acc = accuracy(model, tx, ty)
    test_acc = accuracy(model, ex, ey)
    if verbose:
        print(f"  trained in {time.time()-t0:.1f}s")
        print(f"  final train accuracy {train_acc*100:.2f}%")
        print(f"  final test  accuracy {test_acc*100:.2f}%  (best seen "
              f"{best*100:.2f}%)")
    return model, train_acc, test_acc


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.2)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=20260920)
    args = ap.parse_args()

    print(f"=== train_mlp: {IN_DIM} -> {HID_DIM} (ReLU) -> {OUT_DIM}, float32 ===")
    model, train_acc, test_acc = train(args.epochs, args.batch, args.lr,
                                       weight_decay=args.weight_decay,
                                       seed=args.seed)

    ART.mkdir(parents=True, exist_ok=True)
    out = ART / "mlp_float32.npz"
    np.savez(out, W1=model.W1, b1=model.b1, W2=model.W2, b2=model.b2,
             train_acc=train_acc, test_acc=test_acc,
             arch=np.array([IN_DIM, HID_DIM, OUT_DIM]))
    print(f"saved -> {out}")

    # Weight statistics, because these numbers decide how well int8 will work.
    for name, W in (("W1", model.W1), ("W2", model.W2)):
        per_ch = np.abs(W).max(axis=0)
        print(f"  {name}: shape {W.shape}  std {W.std():.4f}  "
              f"max|w| {np.abs(W).max():.4f}")
        print(f"        per-output-channel max|w| ranges "
              f"{per_ch.min():.4f} .. {per_ch.max():.4f}  "
              f"(ratio {per_ch.max()/max(per_ch.min(),1e-9):.1f}x "
              f"-- this ratio is why per-channel scales beat per-tensor)")


if __name__ == "__main__":
    main()
