import yaml
from utils.trainer import jaxVaeTrainer
from omegaconf import OmegaConf
import traceback

if __name__ == "__main__":
    yaml_path = "/home/iopen/code/JAX_practice/vae/configs/base.yaml"
    config = OmegaConf.load(yaml_path)
    trainer = jaxVaeTrainer(config)
    try:
        trainer.fit()
    except Exception as e:
        traceback.print_exc()
        print(e)
