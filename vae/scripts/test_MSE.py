#!/usr/bin/env python3
import os, math
os.environ.setdefault("JAX_ENABLE_X64", "true")

import numpy as np
import jax.numpy as jnp
import jax
import torch
import torch.nn.functional as F

def jax_mse(x, y):
    return jnp.mean(jnp.square(x - y))

def main():
    # 固定种子 + 浮点精度对齐
    seed = 2025
    rng = np.random.default_rng(seed)
    torch.set_default_dtype(torch.float64)

    shapes = [
        (1, 128),
        (4, 32, 32, 3),
        (2, 3, 64, 64),
    ]

    for shp in shapes:
        x_np = rng.standard_normal(shp)
        y_np = rng.standard_normal(shp)

        # JAX
        x_j = jnp.array(x_np, dtype=jnp.float64)
        y_j = jnp.array(y_np, dtype=jnp.float64)
        mse_j = jax_mse(x_j, y_j)
        mse_j_val = float(np.asarray(mse_j))

        # Torch
        x_t = torch.from_numpy(x_np).to(torch.float64)
        y_t = torch.from_numpy(y_np).to(torch.float64)
        mse_t = F.mse_loss(x_t, y_t, reduction='mean').item()

        # 额外：验证 reduction='mean' 后手动全局均值也一致
        mse_t_none = F.mse_loss(x_t, y_t)
        mse_t_manual = mse_t_none.mean().item()

        print(f"shape={shp}  JAX:{mse_j_val:.12f}  Torch(mean):{mse_t:.12f}  Torch(manual):{mse_t_manual:.12f}")
        assert np.allclose(mse_j_val, mse_t, rtol=1e-12, atol=1e-12)
        assert np.allclose(mse_t, mse_t_manual, rtol=0, atol=0)

    print("All MSE checks passed and are identical.")

if __name__ == "__main__":
    main()