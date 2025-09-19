import yaml
from utils.evaler import jaxVaeEvaler
from omegaconf import OmegaConf
import traceback

if __name__ == "__main__":
    yaml_path = "/home/iopen/code/JAX_practice/vae/configs/base.yaml"
    config = OmegaConf.load(yaml_path)
    
    evaler = jaxVaeEvaler(config)
    try:
        evaler.dataset_eval()
        evaler.show_reconstruction()
        evaler.sample_n(10)
    except Exception as e:
        traceback.print_exc()
        
        print(e)
