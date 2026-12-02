from logging import getLogger
from pathlib import Path
from typing import Union
import torch
import os
from accelerate import Accelerator
from torch.utils.data import DataLoader
from datetime import datetime
from genrec.dataset import AbstractDataset
from genrec.model import AbstractModel
from genrec.tokenizer import AbstractTokenizer
from genrec.utils import get_config, init_seed, init_logger, init_device, \
    get_dataset, get_tokenizer, get_model, get_trainer, log

from datasets import load_from_disk
from datasets import concatenate_datasets

class Pipeline:
    def __init__(
        self,
        model_name: Union[str, AbstractModel],
        dataset_name: Union[str, AbstractDataset],
        tokenizer: AbstractTokenizer = None,
        trainer = None,
        config_dict: dict = None,
        config_file: str = None,
    ):
        self.config = get_config(
            model_name=model_name,
            dataset_name=dataset_name,
            config_file=config_file,
            config_dict=config_dict,
        )

        # Automatically set devices and ddp
        self.config['device'], self.config['use_ddp'] = init_device()
        # Accelerator
        self.project_dir = os.path.join(
            self.config['tensorboard_log_dir'],
            self.config["dataset"],
            self.config["model"]
        )
        pretrained_path = self.config.get('pretrained_model_path')
        retrain = self.config.get('retrain', False)
        finetune = self.config.get('fintune', False)
        self.should_train = pretrained_path is None or retrain or finetune
        finetune_base = self.config.get('fintune_model_path_base') or pretrained_path
        if finetune and not finetune_base:
            raise ValueError("Fine-tuning requires --fintune_model_path_base=<checkpoint>.")
        self.accelerator = Accelerator(log_with='tensorboard', project_dir=self.project_dir)
        self.config['accelerator'] = self.accelerator
        
        # Seed and Logger
        init_seed(self.config['rand_seed'], self.config['reproducibility'])
        init_logger(self.config)
        self.logger = getLogger()
        self.log(f'{self.config}')
        self.log(f'Device: {self.config["device"]}')

        # Dataset
        self.raw_dataset = get_dataset(dataset_name)(self.config)
        self.log(self.raw_dataset)
        self.split_datasets = self.raw_dataset.split()

        # Tokenizer
        if tokenizer is not None:
            self.tokenizer = tokenizer(self.config, self.raw_dataset)
        else:
            assert isinstance(model_name, str), 'Tokenizer must be provided if model_name is not a string.'
            self.tokenizer = get_tokenizer(model_name)(self.config, self.raw_dataset)
        if not self.should_train:
            retain = {'cold_test', 'warm_test', 'test'}
            self.split_datasets = {k: v for k, v in self.split_datasets.items() if k in retain}

        self.tokenized_datasets = self.tokenizer.tokenize(self.split_datasets)

        if retrain or finetune:
            default_path = (
                Path(__file__).resolve().parents[1] / "data/Edit" / self.config["category"]
                / "edit_requests_cold_test_augmented_5_train.json"
            )
            augmented_path = self.config.get("augmented_train_path") or default_path
            augmented = load_from_disk(str(augmented_path))
            original = self.tokenized_datasets["train"]
            self.tokenized_datasets["train"] = augmented if finetune else concatenate_datasets([original, augmented])
            self.log(f'Train dataset size after augmentation: {len(original)} → {len(self.tokenized_datasets["train"])}')
            

        # Model
        with self.accelerator.main_process_first():
            self.model = get_model(model_name)(self.config, self.raw_dataset, self.tokenizer)
            if finetune:
                self.log(f'Fine-tuning from {finetune_base}')
                self.model.load_state_dict(torch.load(finetune_base, map_location="cpu"))

        self.log(self.model.n_parameters)
        # Trainer
        if trainer is not None:
            self.trainer = trainer
        else:
            self.trainer = get_trainer(model_name)(self.config, self.model, self.tokenizer)

    def run(self):
        # DataLoader
        if self.should_train:
            train_dataloader = DataLoader(
                self.tokenized_datasets['train'],
                batch_size=self.config['train_batch_size'],
                shuffle=True,
                collate_fn=self.tokenizer.collate_fn['train']
            )
            val_dataloader = DataLoader(
                self.tokenized_datasets['val'],
                batch_size=self.config['eval_batch_size'],
                shuffle=False,
                collate_fn=self.tokenizer.collate_fn['val']
            )

        test_dataloader = DataLoader(
            self.tokenized_datasets['test'],
            batch_size=self.config['eval_batch_size'],
            shuffle=False,
            collate_fn=self.tokenizer.collate_fn['test']
        )
        cold_test_dataloader = DataLoader(
            self.tokenized_datasets['cold_test'],
            batch_size=self.config['eval_batch_size'],
            shuffle=False,
            collate_fn=self.tokenizer.collate_fn['test']
        )
        warm_test_dataloader = DataLoader(
            self.tokenized_datasets['warm_test'],
            batch_size=self.config['eval_batch_size'],
            shuffle=False,
            collate_fn=self.tokenizer.collate_fn['test']
        )

        start = datetime.now()
        if self.should_train:
            self.trainer.fit(train_dataloader, val_dataloader)
            self.accelerator.wait_for_everyone()
            self.model = self.accelerator.unwrap_model(self.model)
            self.model.load_state_dict(torch.load(self.trainer.saved_model_ckpt, map_location="cpu"))
            if self.accelerator.is_main_process:
                self.log(f'Loaded best model checkpoint from {self.trainer.saved_model_ckpt}')
            end = datetime.now()

            self.log("+++++++++++++++++++++++++++++++++++++++++++++++++++")
            self.log("+++++++++++++++++++++++++++++++++++++++++++++++++++")
            self.log(f'Training took {(end - start).total_seconds() / 60:.2f} minutes')
            self.log("+++++++++++++++++++++++++++++++++++++++++++++++++++")
            self.log("+++++++++++++++++++++++++++++++++++++++++++++++++++")
        else:
            self.model.load_state_dict(torch.load(self.config['pretrained_model_path'], map_location="cpu"))
            if self.accelerator.is_main_process:
                self.log(f'Loaded best model checkpoint from {self.config["pretrained_model_path"]}')

        self.model, test_dataloader, cold_test_dataloader, warm_test_dataloader = self.accelerator.prepare(
            self.model, test_dataloader, cold_test_dataloader, warm_test_dataloader
        )
        self.trainer.model = self.model

        test_results = self.trainer.evaluate(test_dataloader)
        cold_test_results = self.trainer.evaluate(cold_test_dataloader, split='cold_test')
        warm_test_results = self.trainer.evaluate(warm_test_dataloader, split='warm_test')
        
        if self.accelerator.is_main_process:
            for key in test_results:
                self.accelerator.log({f'Test_Metric/{key}': test_results[key]})
        self.log(f'Test Results: {test_results}')
        if self.accelerator.is_main_process:
            for key in cold_test_results:
                self.accelerator.log({f'Cold_Test_Metric/{key}': cold_test_results[key]})
        self.log(f'Cold Test Results: {cold_test_results}')

        if self.accelerator.is_main_process:
            for key in warm_test_results:
                self.accelerator.log({f'Warm_Test_Metric/{key}': warm_test_results[key]})
        self.log(f'Warm Test Results: {warm_test_results}')

        self.trainer.end()

    def log(self, message, level='info'):
        return log(message, self.config['accelerator'], self.logger, level=level)
