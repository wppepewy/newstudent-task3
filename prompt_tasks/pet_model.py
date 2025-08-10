import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import pandas as pd
from typing import List, Dict, Any
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PETModel(nn.Module):
    """PET（Pattern-Exploiting Training）模型"""
    
    def __init__(self, model_name="bert-base-chinese", num_labels=2):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=num_labels
        )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        
        self.pattern = "这是一个{text}的例子"
        self.verbalizer = {"0": "负面", "1": "正面"}
        
    def set_pattern(self, pattern: str):
        self.pattern = pattern
        
    def set_verbalizer(self, verbalizer: Dict[str, str]):
        self.verbalizer = verbalizer
        
    def _apply_pattern(self, text: str) -> str:
        return self.pattern.format(text=text)
        
    def _apply_verbalizer(self, label: int) -> str:
        return self.verbalizer.get(str(label), str(label))
        
    def encode(self, texts: List[str], labels: List[int] = None) -> Dict[str, torch.Tensor]:
        prompted_texts = [self._apply_pattern(text) for text in texts]
        
        inputs = self.tokenizer(
            prompted_texts,
            truncation=True,
            padding=True,
            max_length=512,
            return_tensors="pt"
        )
        
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        if labels is not None:
            inputs["labels"] = torch.tensor(labels, device=self.device)
            
        return inputs
        
    def forward(self, input_ids, attention_mask, labels=None):
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        return outputs
        
    def train(self, train_data_path: str, eval_data_path: str = None,
              output_dir: str = "./output", num_epochs: int = 3,
              batch_size: int = 16, learning_rate: float = 2e-5):
        train_df = pd.read_csv(train_data_path)
        eval_df = pd.read_csv(eval_data_path) if eval_data_path else None
        
        train_texts = train_df["text"].tolist()
        train_labels = train_df["label"].tolist()
        
        if eval_df is not None:
            eval_texts = eval_df["text"].tolist()
            eval_labels = eval_df["label"].tolist()
        else:
            split_idx = int(0.8 * len(train_texts))
            eval_texts = train_texts[split_idx:]
            eval_labels = train_labels[split_idx:]
            train_texts = train_texts[:split_idx]
            train_labels = train_labels[:split_idx]
            
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate)
        
        for epoch in range(num_epochs):
            logger.info(f"Epoch {epoch+1}/{num_epochs}")
            self.model.train()
            train_loss = 0
            
            for i in range(0, len(train_texts), batch_size):
                batch_texts = train_texts[i:i+batch_size]
                batch_labels = train_labels[i:i+batch_size]
                inputs = self.encode(batch_texts, batch_labels)
                optimizer.zero_grad()
                outputs = self.forward(**inputs)
                loss = outputs.loss
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
                
            avg_train_loss = train_loss / (len(train_texts) // batch_size + 1)
            logger.info(f"Average training loss: {avg_train_loss:.4f}")
            
            if eval_texts:
                self.model.eval()
                eval_loss = 0
                correct = 0
                total = 0
                with torch.no_grad():
                    for i in range(0, len(eval_texts), batch_size):
                        batch_texts = eval_texts[i:i+batch_size]
                        batch_labels = eval_labels[i:i+batch_size]
                        inputs = self.encode(batch_texts, batch_labels)
                        outputs = self.forward(**inputs)
                        loss = outputs.loss
                        logits = outputs.logits
                        predictions = torch.argmax(logits, dim=-1)
                        correct += (predictions == inputs["labels"]).sum().item()
                        total += len(batch_labels)
                        eval_loss += loss.item()
                        
                avg_eval_loss = eval_loss / (len(eval_texts) // batch_size + 1)
                accuracy = correct / total
                logger.info(f"Average evaluation loss: {avg_eval_loss:.4f}")
                logger.info(f"Accuracy: {accuracy:.4f}")
                
        torch.save(self.model.state_dict(), f"{output_dir}/model.pt")
        self.tokenizer.save_pretrained(output_dir)
        logger.info(f"Model saved to {output_dir}")
        
    def predict(self, text: str) -> Dict[str, Any]:
        self.model.eval()
        inputs = self.encode([text])
        with torch.no_grad():
            outputs = self.forward(**inputs)
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=-1)
            prediction = torch.argmax(logits, dim=-1)
            
        return {
            "text": text,
            "prediction": prediction.item(),
            "probabilities": probabilities.cpu().numpy().tolist(),
            "verbalized_prediction": self._apply_verbalizer(prediction.item())
        }
