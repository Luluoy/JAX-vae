from models.vae import VAE, ELBO
from flax import nnx
import jax
import jax.numpy as jnp
from tqdm import tqdm

from utils.dataloader import jnumpyLoader
from utils.dataset    import miniDataset

from datetime import datetime
import numpy as np
from typing import Callable, Optional, Union, Tuple
import cv2

def _pretty_units(n: int) -> str:
    units = ["", "K", "M", "B", "T"]
    v = float(n)
    i = 0
    while v >= 1000 and i < len(units) - 1:
        v /= 1000.0
        i += 1
    return f"{v:.2f}{units[i]}"

def count_parameters(module: nnx.Module,
                     trainable_filter: Optional[Callable] = None,
                     pretty: bool = False,
                     verbose: bool = True) -> Union[int, Tuple[int, str]]:
    """
    Count nnx.Module parameters。
    Args:
        - trainable_filter: Filter
        - pretty: retrun human readable string.( For example '12.34M').
        - verbose: print or not (with unit).
    Returns:
        - pretty=False: int
        - pretty=True: (int, str)
    """
    selector = nnx.Param if trainable_filter is None else nnx.All(nnx.Param, trainable_filter)
    param_tree = nnx.state(module, selector)
    def to_array(x):
        return x.value if hasattr(x, "value") else x

    leaves = jax.tree_util.tree_leaves(param_tree)
    total = 0
    for leaf in leaves:
        arr = to_array(leaf)
        total += int(np.prod(arr.shape))

    human = _pretty_units(total)
    if verbose:
        print(f"Total params: {total:,} ({human})")
    return (total, human) if pretty else total

class jaxVaeEvaler(object):
    def __init__(self, cfg:dict):
        self.cfg = cfg
        self.main_key = jax.random.PRNGKey(self.cfg["random_key"])
        self.model = VAE.from_pretrained(
                        self.cfg["pretrained_path"],
                        random_key=self._get_key(),
                        hidden_dims=self.cfg.hidden_dims,
                        latent_dim=self.cfg["latent_dim"])
        self.loss_function = ELBO(kl_weight=self.cfg.kl_weight)

        self.dataset = miniDataset(self.cfg["train_dataset_path"])
        self.eval_dataset = miniDataset(self.cfg["eval_dataset_path"])
        
        self.now = datetime.now()
        count_parameters(self.model, pretty=True, verbose=True)

    def _get_key(self):
        self.main_key, subkey = jax.random.split(self.main_key)
        return nnx.Rngs(subkey)

    def dataset_eval(self):
        self.eval_dataloader = jnumpyLoader(dataset=self.eval_dataset, batch_size=self.cfg["batch_size"], shuffle=True, infinite=False)
        mean_recon = 0
        mean_kld   = 0
        mean_loss  = 0
        with tqdm(total=int(len(self.eval_dataset)/self.cfg["batch_size"]), desc=f'Evaling One Epoch') as eval_pbar:
            for batched_data in self.eval_dataloader:
                x_hat, x, mu, log_var = self.model.forward(batched_data, False, self._get_key())
                recon = self.loss_function.reconstruction_loss(x, x_hat)
                kld   = self.loss_function.closed_form_kl_divergence(log_var, mu)
                loss  = self.loss_function.kl_weight * kld + recon
                mean_recon += recon
                mean_kld   += kld
                mean_loss  += loss
                
                eval_pbar.set_postfix({"Loss":f'{loss:.06f}', "Rec":f'{recon:.06f}', "Kld":f'{kld:.06f}'})
                eval_pbar.update(1)

        print(f"eval_loss: {mean_loss/(int(len(self.eval_dataset)/self.cfg.batch_size))}")
        print(f"eval_reconstruction_loss: {mean_recon/(int(len(self.eval_dataset)/self.cfg.batch_size))}")             
        print(f"eval_kld_loss: {mean_kld/(int(len(self.eval_dataset)/self.cfg.batch_size))}")

    def show_reconstruction(self):
        temp_dataloader = jnumpyLoader(dataset=self.dataset, batch_size=1, shuffle=True, infinite=False)
        while True:
            x_hat, x, mu, log_var = self.model.forward(next(temp_dataloader), False, self._get_key())
            input = jax.device_get(x)[0]
            output = jax.device_get(x_hat)[0]
            input_img = np.clip(input * 255, 0, 255).astype(np.uint8)
            output_img = np.clip(output * 255, 0, 255).astype(np.uint8)


            if input_img.ndim == 3 and input_img.shape[-1] == 3:
                input_img = cv2.cvtColor(input_img, cv2.COLOR_RGB2BGR)
            if output_img.ndim == 3 and output_img.shape[-1] == 3:
                output_img = cv2.cvtColor(output_img, cv2.COLOR_RGB2BGR)

            cv2.imshow("input", input_img)
            cv2.imshow("output", output_img)
            temp_c = cv2.waitKey(0)
            if temp_c == ord('s'):
                import os
                img2save = np.hstack((input_img, output_img))
                os.makedirs("./output/img/reconstruction/", exist_ok=True)
                time_str = datetime.now().strftime("%Y-%m-%d--%H:%M:%S")
                cv2.imwrite(f"./output/img/reconstruction/{time_str}.png", img2save)
            if temp_c == ord('q'):
                break

        cv2.destroyAllWindows()
    def sample_n(self, n: int, save_path: Optional[str] = None, show: bool = True):
        """
        从标准正态分布采样 n*n 个隐变量，生成图像网格。
        Args:
            n: 网格大小 (n*n)
            save_path: 可选保存路径
            show: 是否显示图像
        """
        z = jax.random.normal(self._get_key().params(), (n*n, self.cfg["latent_dim"]))
        
        x_hat = self.model.decode(z, False)
        
        x_hat = jax.device_get(x_hat)
        x_hat = np.clip(x_hat * 255, 0, 255).astype(np.uint8)

        H, W, C = x_hat.shape[1:]
        
        grid_img = np.zeros((n * H, n * W, C), dtype=np.uint8)
        
        for i in range(n):
            for j in range(n):
                idx = i * n + j
                start_h, end_h = i * H, (i + 1) * H
                start_w, end_w = j * W, (j + 1) * W
                grid_img[start_h:end_h, start_w:end_w] = x_hat[idx]

        if C == 3:
            grid_img = cv2.cvtColor(grid_img, cv2.COLOR_RGB2BGR)

        if save_path:
            cv2.imwrite(save_path, grid_img)
            print(f"Grid saved to: {save_path}")

        if show:
            cv2.imshow(f"Generated Grid {n}x{n}", grid_img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        
        return grid_img

    