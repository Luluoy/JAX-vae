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

from utils import dataloader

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

class jaxVaeTrainer(object):
    def __init__(self, cfg:dict):
        self.cfg = cfg
        self.main_key = jax.random.PRNGKey(self.cfg["random_key"])
        self.model = VAE(random_key=self._get_key(),
                        hidden_dims=self.cfg.hidden_dims,
                        latent_dim=self.cfg["latent_dim"])
        self.loss_function = ELBO(kl_weight=self.cfg.kl_weight)
        self.checkpointer = ocp.StandardCheckpointer()
        
        self.tx = optax.adamw(
                learning_rate=optax.exponential_decay(
                    self.cfg.get("learning_rate", 3e-4), transition_steps=10_000, decay_rate=0.1, staircase=False
                )
            )
        self.optimizer = nnx.Optimizer(self.model, self.tx, wrt=nnx.Param)
        self.dataset = miniDataset(self.cfg["train_dataset_path"])
        self.eval_dataset = miniDataset(self.cfg["eval_dataset_path"])
        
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

    def _report(self, loss_dict):
        if self.reporter != None:
            self.reporter.report(loss_dict)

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
        temp = f'{self.cfg["output_path"]}/{self.now.strftime("%Y-%m-%d--%H:%M:%S")}'
        os.makedirs(temp, exist_ok=True)

        dirs = [d for d in os.listdir(temp) if d.isdigit() and os.path.isdir(os.path.join(temp, d))]
        dirs_sorted = sorted(dirs, key=lambda x: int(x))

        max_keep = int(self.cfg["max_save"])
        while len(dirs_sorted) >= max_keep:
            oldest = dirs_sorted.pop(0)
            shutil.rmtree(os.path.join(temp, oldest), ignore_errors=True)

        saving_dir = os.path.join(temp, str(step + 1))
        saving_path = os.path.join(saving_dir, "state")
        if os.path.exists(saving_dir):
            shutil.rmtree(saving_dir, ignore_errors=True)
        os.makedirs(saving_dir, exist_ok=True)

        self.checkpointer.save(saving_path, state)

    def fit(self):
        """
        Start fitting the model.
        """
        try:
            for step in range(self.cfg["num_epoch"]):
                self.dataloader = jnumpyLoader(dataset=self.dataset, batch_size=self.cfg["batch_size"], shuffle=True, infinite=False)
                with tqdm(total=int(len(self.dataset)/self.cfg["batch_size"]), desc=f'Training Epoch {step+1}/{self.cfg["num_epoch"]}') as pbar:
                    for data_index, batched_data in enumerate(self.dataloader):
                        loss = self._single_step(batched_data, train=True)
                        loss = float(loss)
                        
                        if data_index % self.cfg["report_per_step"] == self.cfg["report_per_step"]-1:
                            self._report({
                                    'loss': loss,
                                })

                        jax.block_until_ready(loss)

                        pbar.set_postfix({"Loss":f'{loss:.06f}'})
                        pbar.update(1)
                    
                if step % self.cfg["save_per_step"] == self.cfg["save_per_step"]-1:
                            self._save_checkpoint(step)

                if step % self.cfg["eval_per_step"] == self.cfg["eval_per_step"] -1:
                    self.eval_dataloader = jnumpyLoader(dataset=self.eval_dataset, batch_size=self.cfg["batch_size"], shuffle=True, infinite=False)
                    mean_recon = 0
                    mean_kld   = 0
                    mean_loss  = 0
                    with tqdm(total=int(len(self.eval_dataset)/self.cfg["batch_size"]), desc=f'Evaling Epoch {step+1}/{self.cfg["num_epoch"]}') as eval_pbar:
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
                    self._report({
                            'eval_loss': mean_loss/int(len(self.eval_dataset)/self.cfg["batch_size"]),
                            'eval_reconstruction_loss':mean_recon/int(len(self.eval_dataset)/self.cfg["batch_size"]),
                            'eval_kld_loss':mean_kld/int(len(self.eval_dataset)/self.cfg["batch_size"])
                        })
                                        
        finally:
            self.checkpointer.wait_until_finished()