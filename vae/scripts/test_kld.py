#!/usr/bin/env python3
import os
os.environ.setdefault("JAX_ENABLE_X64", "true")  # 提高对齐精度
import numpy as np
import jax
import jax.numpy as jnp
import torch
import math

def closed_form_kl(mu, var):
    # KL(N(mu, var) || N(0,1)) = 0.5 * (mu^2 + var - 1 - log var)
    return 0.5 * (mu**2 + var - 1.0 - jnp.log(var))

def closed_form_kl_torch(mu, var):
    return 0.5 * (mu**2 + var - 1.0 - torch.log(var))

def main():
    # 固定种子
    seed = 2025
    np.random.seed(seed)
    torch.manual_seed(seed)
    key = jax.random.PRNGKey(seed)

    # 配置
    B, D = 1, 128
    dtype_np = np.float64  # 用双精度严格对齐
    dtype_jnp = jnp.float64
    dtype_torch = torch.float64

    # 构造 mu 与 var（常量）
    mu_np = np.full((B, D), 1.0, dtype=dtype_np)
    var_np = np.full((B, D), 2.0, dtype=dtype_np)

    mu_jax = jnp.array(mu_np, dtype=dtype_jnp)
    var_jax = jnp.array(var_np, dtype=dtype_jnp)

    mu_torch = torch.from_numpy(mu_np).to(dtype_torch)
    var_torch = torch.from_numpy(var_np).to(dtype_torch)

    # 解析 KL（逐元素），再做 batch-mean
    kl_jax = closed_form_kl(mu_jax, var_jax)     # (B, D)
    kl_torch = closed_form_kl_torch(mu_torch, var_torch)  # (B, D)

    # 约定：先对特征维求和，再对 batch 求均值（与你训练里常见实现一致）
    kl_jax_reduced = jnp.mean(jnp.sum(kl_jax, axis=1), axis=0)
    kl_torch_reduced = torch.mean(torch.sum(kl_torch, dim=1), dim=0)

    # 转回 numpy 做严格比较
    kl_jax_val = np.asarray(kl_jax_reduced)
    kl_torch_val = kl_torch_reduced.detach().cpu().numpy()

    print(f"JAX KL (closed-form):   {kl_jax_val:.12f}")
    print(f"PyTorch KL (closed-form): {kl_torch_val:.12f}")

    # 断言一致性
    assert np.allclose(kl_jax_val, kl_torch_val, rtol=1e-10, atol=1e-12), "Closed-form KL mismatch!"

    # 额外：蒙特卡洛检验（共享同一 ε）
    # 生成共享标准正态噪声 ε（用 numpy 确保一致），然后分别在 JAX/torch 中用 reparameterization
    eps_np = np.random.normal(size=(B, D)).astype(dtype_np)
    eps_jax = jnp.array(eps_np, dtype=dtype_jnp)
    eps_torch = torch.from_numpy(eps_np).to(dtype_torch)

    std_jax = jnp.sqrt(var_jax)
    std_torch = torch.sqrt(var_torch)

    z_jax = mu_jax + std_jax * eps_jax
    z_torch = mu_torch + std_torch * eps_torch

    # 对于 N(mu,var) 与 N(0,1) 的 KL，解析值与样本无关；
    # 这里给出一个一致性的 sanity check：样本估计的对数比值的 batch-mean 近似解析 KL。
    # 注意：这只是一个额外检查，不作为严格断言（单样本噪声方差较大）。
    logp_jax = -0.5 * (jnp.log(2 * jnp.pi * var_jax) + (z_jax - mu_jax) ** 2 / var_jax)
    logq_jax = -0.5 * (jnp.log(2 * jnp.pi) + (z_jax) ** 2)
    mc_kl_jax = jnp.mean(jnp.sum(logp_jax - logq_jax, axis=1))

    log2pi_t = torch.log(torch.tensor(2 * math.pi, dtype=mu_torch.dtype, device=mu_torch.device))

    logp_torch = -0.5 * (torch.log(var_torch) + (z_torch - mu_torch) ** 2 / var_torch + log2pi_t)
    logq_torch = -0.5 * (z_torch ** 2 + log2pi_t)
    mc_kl_torch = torch.mean(torch.sum(logp_torch - logq_torch, dim=1))

    mc_kl_jax_val = float(mc_kl_jax)
    mc_kl_torch_val = float(mc_kl_torch.detach().cpu().numpy())

    print(f"JAX KL (MC, 1 sample):   {mc_kl_jax_val:.12f}")
    print(f"PyTorch KL (MC, 1 sample): {mc_kl_torch_val:.12f}")
    print("Note: MC estimate with 1 sample is noisy; it should be close to the closed-form as samples increase.")

    print("All checks passed.")

if __name__ == "__main__":
    main()