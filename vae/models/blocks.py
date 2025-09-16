from flax import nnx
import jax.numpy as jnp

class Mld(nnx.Module):
    def __init__(self, input_channels: int, coefficient:float, output_channels: int, rngs=None):
        if rngs == None:
            rngs = nnx.Rngs(333)
        self.linear_1 = nnx.Linear(input_channels, int(input_channels/coefficient), rngs=rngs)
        self.linear_2 = nnx.Linear(int(input_channels/coefficient),output_channels, rngs=rngs)
    def __call__(self, x):
        return self.linear_2(nnx.gelu(self.linear_1(x)))

class EncoderBlock(nnx.Module):
    def __init__(self, input_features: int, output_features: int, *, rngs: nnx.Rngs):
        self.conv = nnx.Conv(
            in_features = input_features,
            out_features=output_features,
            kernel_size=(3, 3),
            strides=(2, 2),
            padding=1,
            rngs=rngs,
        )
        self.bn = nnx.BatchNorm(
            num_features=output_features,
            use_running_average=False,
            rngs=rngs,
        )

    def __call__(self, x, train: bool):
        return nnx.gelu(self.bn(self.conv(x), use_running_average = not train))


class Encoder(nnx.Module):
    def __init__(self, in_channels: int , hidden_dims: list, latent_dim: list, rngs: nnx.Rngs):
        # 一个 rngs 可用于构造多层；若想每层独立子键，可手动 split
        hidden_dims = [in_channels] + hidden_dims
        self.blocks = [EncoderBlock(input_features=hidden_dims[i], output_features=hidden_dims[i+1], rngs=rngs) for i in range(len(hidden_dims)-1)]
        self.fc_mu = Mld(hidden_dims[-1]*4, 2, latent_dim, rngs=rngs)
        self.fc_var = Mld(hidden_dims[-1]*4, 2, latent_dim, rngs=rngs)

    def __call__(self, x, train: bool):
        for block in self.blocks:
            x = block(x, train)
        x = jnp.reshape(x, (x.shape[0], -1))
        mu = self.fc_mu(x)
        var = self.fc_var(x)
        return mu, var

class DecoderBlock(nnx.Module):
    def __init__(self, input_features: int, output_features: int, *, rngs: nnx.Rngs):
        self.conv_transpose = nnx.ConvTranspose(
            in_features = input_features,
            out_features=output_features,
            kernel_size=(3, 3),
            strides=(2, 2),
            rngs=rngs,
        )
        self.bn = nnx.BatchNorm(
            num_features=output_features,
            use_running_average=True,
            rngs=rngs,
        )

    def __call__(self, x, train: bool):
        return nnx.gelu(self.bn(self.conv_transpose(x), use_running_average = not train))

class finalLayerBlock(nnx.Module):
    def __init__(self, features: int, *, rngs: nnx.Rngs):
        self.conv_transpose_1 = nnx.ConvTranspose(features,
                                            features,
                                            kernel_size=(3, 3),
                                            strides=(2, 2),
                                            rngs=rngs)
        self.bn_1 = nnx.BatchNorm(features, use_running_average=True, rngs=rngs)
        self.conv_transpose_2 = nnx.ConvTranspose(features,
                                            features,
                                            kernel_size=(3, 3),
                                            strides=(2, 2),
                                            rngs=rngs)
        self.bn_2 = nnx.BatchNorm(features, use_running_average=True, rngs=rngs)
        self.conv = nnx.Conv(in_features= features,
                            out_features= 3,
                            kernel_size= (3, 3),
                            strides=(2, 2), 
                            padding= 1,
                            rngs=rngs)

    def __call__(self, x, train):
        return nnx.tanh(self.conv(
            self.bn_2(nnx.gelu(
            self.conv_transpose_2(
                self.bn_1(nnx.gelu(
                    self.conv_transpose_1(x)),use_running_average=not train))),
                    use_running_average=not train)
        ))

class Decoder(nnx.Module):
    def __init__(self, hidden_dims, latent_dim, rngs: nnx.Rngs):
        hidden_dims.reverse()
        r_hidden_dims = hidden_dims
        self.mld_input = Mld(latent_dim, 0.5, latent_dim*4, rngs=rngs)
        self.blocks = [DecoderBlock(input_features=r_hidden_dims[i],
                                    output_features=r_hidden_dims[i+1],
                                    rngs=rngs)
                                    for i in range(len(r_hidden_dims)-1)]
        self.final_layer = finalLayerBlock(features = hidden_dims[-1], rngs=rngs)

    def __call__(self, x, train: bool):
        x = self.mld_input(x)
        x = jnp.reshape(x, (x.shape[0], 2, 2, -1))
        for block in self.blocks:
            x = block(x, train)        
        return self.final_layer(x, train)
