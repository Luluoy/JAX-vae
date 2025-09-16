from utils.dataset import miniDataset
from utils.dataloader import jnumpyLoader
from flax import nnx
import jax
import jax.numpy as jnp



if __name__ == "__main__":
    rngs = nnx.Rngs(333)

    # 构建模型（参数将于首次前向时懒初始化）
    hidden_dims = [8, 16, 32, 64, 128]
    model = Decoder(hidden_dims, latent_dim=128, rngs=rngs)
    # model = Encoder(hidden_dims, latent_dim=128, rngs=rngs)

    # 可选：用一次 dummy 触发 lazy 初始化（也可直接用真实 batch）
    dummy_input = jnp.ones((1, 128), dtype=jnp.float32)
    _ = model(dummy_input, train=True)

    # dataset = miniDataset("/home/iopen/code/dataset/pokemon_64")
    # dataloader = jnumpyLoader(dataset=dataset, batch_size=1, shuffle=True)

    # for batched_data in dataloader:
    #     mu, var = model(batched_data, train=True)
    #     print(mu.shape)
    #     break
    batched_data = jnp.ones((1, 128), dtype=jnp.float32)
    y = model(batched_data, train=True)
    print(y.shape)