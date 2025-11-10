from datasets import load_dataset
from transformers import AutoTokenizer
from sklearn.model_selection import train_test_split
import pandas as pd
from config import config

class DataProcessor:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    
    def load_data(self):
        """Load and prepare the dataset"""
        # Using IMDB dataset for binary sentiment classification
        dataset = load_dataset(config.DATASET_NAME)
        return dataset
    
    def tokenize_function(self, examples):
        """Tokenize the examples"""
        return self.tokenizer(
            examples["text"],
            padding="max_length",
            truncation=True,
            max_length=config.MAX_LENGTH,
            return_tensors="pt"
        )
    
    def prepare_datasets(self):
        """Prepare datasets for training"""
        dataset = self.load_data()
        
        # Tokenize all datasets
        tokenized_datasets = dataset.map(self.tokenize_function, batched=True)
        
        # Rename columns to match what trainer expects
        tokenized_datasets = tokenized_datasets.rename_column("label", "labels")
        
        # Set format for PyTorch
        tokenized_datasets.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
        
        return tokenized_datasets
    
    def get_class_weights(self, dataset):
        """Calculate class weights for imbalanced datasets"""
        import numpy as np
        from sklearn.utils.class_weight import compute_class_weight
        
        labels = dataset["train"]["labels"]
        class_weights = compute_class_weight(
            'balanced',
            classes=np.unique(labels),
            y=labels
        )
        return torch.tensor(class_weights, dtype=torch.float)