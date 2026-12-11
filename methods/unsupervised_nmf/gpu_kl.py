"""Optional Apple GPU implementation of the team's alternating generalized-KL updates."""
import numpy as np


def factor(magnitude, b, w, iterations=250):
    import mlx.core as mx

    mx.set_default_device(mx.gpu)
    magnitude, b, w = [mx.array(np.ascontiguousarray(x, dtype=np.float32)) for x in (magnitude, b, w)]

    @mx.compile
    def step(mag, basis, activations):
        ratio = mag / mx.maximum(basis @ activations, 1e-10)
        basis = basis * ((ratio @ activations.T) / mx.maximum(activations.sum(axis=1), 1e-10))
        ratio = mag / mx.maximum(basis @ activations, 1e-10)
        activations = activations * ((basis.T @ ratio) / mx.maximum(basis.sum(axis=0)[:, None], 1e-10))
        return basis, activations

    for _ in range(iterations):
        b, w = step(magnitude, b, w)
        mx.eval(b, w)
    return np.asarray(b).copy(), np.asarray(w).copy()
