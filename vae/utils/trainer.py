from models.vae import VAE, ELBO
from utils.reporter import wandbReporter
import optax
from flax import nnx
import jax
import os
from tqdm import tqdm
import orbax.checkpoint as ocp
import shutil

from utils.dataloader import jnumpyLoader
from utils.dataset    import miniDataset

from datetime import datetime
import numpy as np
from typing import Callable, Optional, Union, Tuple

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
    def _pretty_units(n: int) -> str:
        units = ["", "K", "M", "B", "T"]
        v = float(n)
        idx = 0
        while v >= 1000 and idx < len(units) - 1:
            v /= 1000.0
            idx += 1
        return f"{v:.2f}{units[idx]}"

    if trainable_filter is None:
        param_tree = nnx.state(module, nnx.Param)
    else:
        param_tree = nnx.state(module, nnx.All(nnx.Param, trainable_filter))

    leaves = jax.tree_util.tree_leaves(param_tree)
    total = 0
    for p in leaves:
        arr = p.value  # nnx.Param -> 真实数组在 .value
        total += int(np.prod(arr.shape))

    human = _pretty_units(total)
    if verbose:
        print(f"Total params: {total:,} ({human})")
    return (total, human) if pretty else total

class jaxVaeTrainer(object):
    def __init__(self, cfg:dict):
        self.cfg = cfg
        self.main_key = jax.random.PRNGKey(self.cfg["random_key"])
        self.model = VAE(random_key=self._get_key(), latent_dim=self.cfg["latent_dim"])
        self.loss_function = ELBO(kl_weight=self.cfg.kl_weight)
        self.checkpointer = ocp.StandardCheckpointer()
        
        self.tx = optax.adamw(
                learning_rate=optax.exponential_decay(
                    self.cfg.get("learning_rate", 3e-4), transition_steps=10_000, decay_rate=0.1, staircase=False
                )
            )
        self.optimizer = nnx.Optimizer(self.model, self.tx, wrt=nnx.Param)
        self.dataset = miniDataset(self.cfg["dataset_path"])
        self.dataloader = jnumpyLoader(dataset=self.dataset, batch_size=self.cfg["batch_size"], shuffle=True)

        self.now = datetime.now()
        self.reporter = wandbReporter({
            "architecture": type(self.model).__name__,
            "latent_dim": self.cfg.latent_dim,
            "learning_rate": self.cfg.learning_rate,
            "batch_size": self.cfg.batch_size,
            "num_epoch": self.cfg.num_epoch,
            "optimizer": "AdamW",
        }, now=self.now) if self.cfg["report_to"] == "wandb" else None

        count_parameters(self.model, pretty=True, verbose=True)

    def _get_key(self):
        self.main_key, subkey = jax.random.split(self.main_key)
        return nnx.Rngs(subkey)

    def _report(self, loss):
        if self.reporter != None:
            self.reporter.report({
                        'loss': loss,
                    })

    def _single_step(self, batched_data:jax.Array, train:bool)->tuple:
        def _loss(model, batched_data, train, rng_key):
            x_hat, x, mu, log_var = model.forward(batched_data, train, rng_key)
            return self.loss_function(x, x_hat, log_var, mu)
        loss, grads = nnx.value_and_grad(_loss)(
            self.model, batched_data, train, self._get_key()
        )
        self.optimizer.update(grads)
        return loss

    def _save_checkpoint(self, step):
        _, state = nnx.split(self.model)
        path = f'{self.cfg["output_path"]}/{self.now.strftime("%Y-%m-%d--%H:%M:%S")}/{step+1}/state'
        if os.path.exists(path):
            shutil.rmtree(path)
        self.checkpointer.save(path, state)

    def fit(self):
        """
        Start fitting the model.
        """
        with tqdm(total=self.cfg["num_epoch"], desc=f'Training Epoch') as pbar:
            try:
                for step in range(self.cfg["num_epoch"]):
                    loss = self._single_step(next(self.dataloader), train=True)
                    loss = float(loss)
                    
                    if step % self.cfg["report_per_step"] == self.cfg["report_per_step"]-1:
                        self._report(loss)
                    
                    if step % self.cfg["save_per_step"] == self.cfg["save_per_step"]-1:
                        self._save_checkpoint(step)

                    jax.block_until_ready(loss)

                    pbar.set_postfix({"Loss":f'{loss:.06f}'})
                    pbar.update(1)
            finally:
                self.checkpointer.wait_until_finished()