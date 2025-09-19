import wandb
import time
from datetime import datetime
from abc import ABC

class Reporter(ABC):
    def report(self, report_dict:dict) -> None:
        pass

class wandbReporter(Reporter):
    def __init__(self, project_config, now=None) -> None:
        self.now = now
        if self.now == None:
            self.now = datetime.now()
        wandb.init(project="JAX-vae", 
            name=f'vae-run-{self.now.strftime("%Y-%m-%d %H:%M:%S")}',
                config=project_config, mode="offline")
    def report(self, report_dict:dict) -> None:
        wandb.log(report_dict)