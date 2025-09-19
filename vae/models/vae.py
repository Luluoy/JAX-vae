import jax
import jax.numpy as jnp
import flax.nnx as nnx
from typing import Tuple, Dict
from jax import jit
from jaxlib.mlir.dialects.sparse_tensor import out
from jaxlib.mlir.dialects.stablehlo import rng
from models.blocks import Encoder, Decoder
from termcolor import cprint

class ELBO(object):
    """
    Evidence Lower BOund (ELBO) loss function.
    """
    def __init__(self, kl_weight=0.0075):
        self.kl_weight = kl_weight

    def __call__(self, x:jax.Array, x_hat:jax.Array, log_var:jax.Array, mu:jax.Array) -> jax.Array:
        """
        Compute the ELBO loss.
        Args:
            x: Input data.
            x_hat: Decoded data.
        Returns:
            ELBO loss.
        """
        kld_loss = self.closed_form_kl_divergence(log_var, mu)
        reconstruction_loss = self.reconstruction_loss(x, x_hat)
        # cprint(kld_loss.shape, "red")
        # cprint(reconstruction_loss.shape, "yellow")
        return self.kl_weight * \
            kld_loss + reconstruction_loss


    def closed_form_kl_divergence(self, log_var:jax.Array, mu:jax.Array) -> jax.Array:
        """
        Closed-form KL divergence.
        Args:
            log_var: Log of the variance.
            mu: Mean.
        Returns:
            KL divergence.
        KL(N(\mu, \sigma), N(0, 1)) = \log \frac{1}{\sigma} + \frac{\sigma^2 + \mu^2}{2} - \frac{1}{2}
        """
        # kld_loss = torch.mean(-0.5 * torch.sum(1 + log_var - mu ** 2 - log_var.exp(), dim = 1), dim = 0)
        return jnp.mean(-0.5 * jnp.sum(1 + log_var - mu ** 2 - jnp.exp(log_var), axis = 1), axis = 0)

    def reconstruction_loss(self, x:jax.Array, x_hat:jax.Array) -> jax.Array:
        """
        Reconstruction loss.
        Args:
            x: Input data.
            x_hat: Decoded data.
        Returns:
            Reconstruction loss.
        """
        return jnp.mean(jnp.square(x - x_hat))

@jit
def sample(rng_key, shape:tuple) -> jax.Array:
        """
        Samples from the latent space and return the corresponding
        image space map.
        Args:
            rng_key: Random key.
            shape: (batchsize, latent_dim).
        Returns:
            (jax.Array) Sample from N(0, 1)
        """
        return jax.random.normal(rng_key, shape)

class VAE(nnx.Module):
    """
    Variational Autoencoder (VAE) model.

    Attributes:
        latent_dim: Dimension of the latent space.
    """
    def __init__(self,
                    random_key,
                    in_channels: int=3,
                    latent_dim: int=128,
                    hidden_dims: list=None,
                    ):
        
        self.latent_dim = latent_dim
        self.hidden_dims = hidden_dims
        self.in_channels = in_channels

        if self.hidden_dims is None:
            self.hidden_dims = [8, 16, 32, 64, 128]

        self.construct_network(random_key)

    def forward(self, input: jax.Array, train:bool, rng_key) -> jax.Array:
        mu, log_var = self.encode(input, train)
        
        z = self.reparameterize(mu, log_var, rng_key)
        return  [self.decode(z, train), input, mu, log_var]

    def construct_network(self, rng_key):
        """
        Construct the network.
        """
        self.encoder = Encoder(
                            in_channels = self.in_channels,
                            hidden_dims=self.hidden_dims,
                            latent_dim=self.latent_dim,
                            rngs=rng_key)
        self.decoder = Decoder(hidden_dims=self.hidden_dims,
                            latent_dim=self.latent_dim,
                            rngs=rng_key)

    @classmethod
    def from_pretrained(cls, model_path,
                        random_key,
                        in_channels: int=3,
                        latent_dim: int=128,
                        hidden_dims: list=None):
        abstract_model = cls(random_key, in_channels, latent_dim, hidden_dims)
        graphdef, abstract_state = nnx.split(abstract_model)

        import orbax.checkpoint as ocp
        import numpy as np
        checkpointer = ocp.StandardCheckpointer()
        state_restored = checkpointer.restore(model_path, abstract_state)
        model = nnx.merge(graphdef, state_restored)

        return model

    def encode(self, x:jax.Array, train:bool) -> jax.Array:
        """
        Encode the input data into a latent space.
        Args:
            encoder: Eecoder module.
            x: Input data.
                shape: (batch_size, height, width, channels)
        Returns:
            Latent space representation of the input data.
                shape: (2, batch_size, latent_dim)
        """
        return self.encoder(x, train)
    
    def decode(self, z:jax.Array,train:bool) -> jax.Array:
        """
        Decode the latent space representation into the original data.
        Args:
            decoder: Decoder module.
            z: Latent space representation.
                shape: (batch_size, latent_dim)
        Returns:
            Decoded data.
                shape: (batch_size, height, width, channels)
        """
        return self.decoder(z, train)

    def reparameterize(self, mu: jax.Array, logvar: jax.Array, rng_key) -> jax.Array:
        """
        Reparameterization trick: sample from N(mu, var) using N(0,1).
        Args:
            rng_key: JAX PRNGKey
            mu: Mean of latent Gaussian [B, D]
            logvar: Log variance of latent Gaussian [B, D]
        Returns: 
            Sample z ~ N(mu, var) [B, D]
        """
        std = jnp.exp(0.5 * logvar)
        key = rng_key.params()                      # 取出一个 PRNGKey
        eps = jax.random.normal(key, mu.shape)         
        return mu + eps * std
    