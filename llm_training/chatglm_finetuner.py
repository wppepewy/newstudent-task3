import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel, TrainingArguments, Trainer
import json
from typing import List, Dict, Any
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ChatGLMFineTuner:
    """ChatGLM-6B微调器"""
    
    def __init__(self, model_name="THUDM/chatglm-6b"):
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        
    def _prepare_data(self, data_path: str) -> List[Dict[str, str]]:
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        processed_data = []
        for item in data:
            instruction = item.get("instruction", "")
            input_text = item.get("input", "")
            output = item.get("output", "")
            
            if input_text:
                input_text = f"指令：{instruction}\n输入：{input_text}\n回答："
            else:
                input_text = f"指令：{instruction}\n回答："
                
            processed_data.append({
                "input": input_text,
                "output": output
            })
            
        return processed_data
        
    def _tokenize_data(self, data: List[Dict[str, str]]) -> List[Dict[str, torch.Tensor]]:
        tokenized_data = []
        for item in data:
            input_text = item["input"]
            output_text = item["output"]
            input_ids = self.tokenizer.encode(input_text, return_tensors="pt")
            output_ids = self.tokenizer.encode(output_text, return_tensors="pt")
            combined_ids = torch.cat([input_ids, output_ids], dim=1)
            
            tokenized_data.append({
                "input_ids": combined_ids.squeeze(),
                "attention_mask": torch.ones_like(combined_ids).squeeze()
            })
            
        return tokenized_data
        
    def finetune(self, train_data_path: str, eval_data_path: str = None,
                 output_dir: str = "./output", num_epochs: int = 3,
                 batch_size: int = 4, learning_rate: float = 2e-5):
        train_data = self._prepare_data(train_data_path)
        tokenized_train_data = self._tokenize_data(train_data)
        
        if eval_data_path:
            eval_data = self._prepare_data(eval_data_path)
            tokenized_eval_data = self._tokenize_data(eval_data)
        else:
            split_idx = int(0.8 * len(tokenized_train_data))
            tokenized_eval_data = tokenized_train_data[split_idx:]
            tokenized_train_data = tokenized_train_data[:split_idx]
            
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=num_epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            learning_rate=learning_rate,
            warmup_steps=500,
            logging_steps=100,
            save_steps=1000,
            eval_steps=1000,
            evaluation_strategy="steps",
            save_strategy="steps",
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            report_to=None,
        )
        
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=tokenized_train_data,
            eval_dataset=tokenized_eval_data,
            tokenizer=self.tokenizer,
        )
        
        logger.info("开始微调...")
        trainer.train()
        
        trainer.save_model()
        self.tokenizer.save_pretrained(output_dir)
        
        logger.info(f"模型已保存到 {output_dir}")
        
        return trainer
