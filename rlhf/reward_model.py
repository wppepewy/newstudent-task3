import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import json
from typing import List, Dict, Any
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RewardModel(nn.Module):
    """奖励模型"""
    
    def __init__(self, model_name="gpt2"):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=1
        )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        
    def encode(self, texts: List[str]) -> Dict[str, torch.Tensor]:
        inputs = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=512,
            return_tensors="pt"
        )
        
        return {k: v.to(self.device) for k, v in inputs.items()}
        
    def forward(self, input_ids, attention_mask):
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.logits.squeeze(-1)
        
    def compute_loss(self, chosen_ids, chosen_mask, rejected_ids, rejected_mask):
        chosen_rewards = self.forward(chosen_ids, chosen_mask)
        rejected_rewards = self.forward(rejected_ids, rejected_mask)
        loss = -torch.log(torch.sigmoid(chosen_rewards - rejected_rewards)).mean()
        return loss
        
    def train(self, train_data_path: str, eval_data_path: str = None,
              output_dir: str = "./output", num_epochs: int = 3,
              batch_size: int = 16, learning_rate: float = 1e-5):
        with open(train_data_path, 'r', encoding='utf-8') as f:
            train_data = json.load(f)
            
        if eval_data_path:
            with open(eval_data_path, 'r', encoding='utf-8') as f:
                eval_data = json.load(f)
        else:
            split_idx = int(0.8 * len(train_data))
            eval_data = train_data[split_idx:]
            train_data = train_data[:split_idx]
            
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate)
        
        for epoch in range(num_epochs):
            logger.info(f"Epoch {epoch+1}/{num_epochs}")
            self.model.train()
            train_loss = 0
            
            for i in range(0, len(train_data), batch_size):
                batch_data = train_data[i:i+batch_size]
                chosen_texts = [item["chosen"] for item in batch_data]
                rejected_texts = [item["rejected"] for item in batch_data]
                chosen_inputs = self.encode(chosen_texts)
                rejected_inputs = self.encode(rejected_texts)
                optimizer.zero_grad()
                loss = self.compute_loss(
                    chosen_inputs["input_ids"],
                    chosen_inputs["attention_mask"],
                    rejected_inputs["input_ids"],
                    rejected_inputs["attention_mask"]
                )
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
                
            avg_train_loss = train_loss / (len(train_data) // batch_size + 1)
            logger.info(f"Average training loss: {avg_train_loss:.4f}")
            
            if eval_data:
                self.model.eval()
                eval_loss = 0
                with torch.no_grad():
                    for i in range(0, len(eval_data), batch_size):
                        batch_data = eval_data[i:i+batch_size]
                        chosen_texts = [item["chosen"] for item in batch_data]
                        rejected_texts = [item["rejected"] for item in batch_data]
                        chosen_inputs = self.encode(chosen_texts)
                        rejected_inputs = self.encode(rejected_texts)
                        loss = self.compute_loss(
                            chosen_inputs["input_ids"],
                            chosen_inputs["attention_mask"],
                            rejected_inputs["input_ids"],
                            rejected_inputs["attention_mask"]
                        )
                        eval_loss += loss.item()
                        
                avg_eval_loss = eval_loss / (len(eval_data) // batch_size + 1)
                logger.info(f"Average evaluation loss: {avg_eval_loss:.4f}")
                
        torch.save(self.model.state_dict(), f"{output_dir}/reward_model.pt")
        self.tokenizer.save_pretrained(output_dir)
        logger.info(f"Reward model saved to {output_dir}")
        
    def predict(self, text: str) -> float:
        self.model.eval()
        inputs = self.encode([text])
        with torch.no_grad():
            reward = self.forward(inputs["input_ids"], inputs["attention_mask"])
            
        return reward.item()
