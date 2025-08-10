import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import json
from typing import List, Dict, Any
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class QAModel(nn.Module):
    """基于T5的问答模型"""
    
    def __init__(self, model_name="t5-base"):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        
    def encode(self, texts: List[str], max_length: int = 512) -> Dict[str, torch.Tensor]:
        inputs = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt"
        )
        
        return {k: v.to(self.device) for k, v in inputs.items()}
        
    def decode(self, token_ids: torch.Tensor) -> List[str]:
        return self.tokenizer.batch_decode(token_ids, skip_special_tokens=True)
        
    def forward(self, input_ids, attention_mask, labels=None):
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        return outputs
        
    def generate(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                 max_length: int = 128, num_beams: int = 4) -> torch.Tensor:
        return self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=max_length,
            num_beams=num_beams,
            early_stopping=True,
            pad_token_id=self.tokenizer.pad_token_id
        )
        
    def train(self, train_data_path: str, eval_data_path: str = None,
              output_dir: str = "./output", num_epochs: int = 3,
              batch_size: int = 16, learning_rate: float = 2e-5):
        with open(train_data_path, 'r', encoding='utf-8') as f:
            train_data = json.load(f)
            
        if eval_data_path:
            with open(eval_data_path, 'r', encoding='utf-8') as f:
                eval_data = json.load(f)
        else:
            split_idx = int(0.8 * len(train_data))
            eval_data = train_data[split_idx:]
            train_data = train_data[:split_idx]
            
        train_questions = [item["question"] for item in train_data]
        train_answers = [item["answer"] for item in train_data]
        
        if eval_data:
            eval_questions = [item["question"] for item in eval_data]
            eval_answers = [item["answer"] for item in eval_data]
            
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate)
        
        for epoch in range(num_epochs):
            logger.info(f"Epoch {epoch+1}/{num_epochs}")
            self.model.train()
            train_loss = 0
            
            for i in range(0, len(train_questions), batch_size):
                batch_questions = train_questions[i:i+batch_size]
                batch_answers = train_answers[i:i+batch_size]
                inputs = self.encode(batch_questions)
                targets = self.encode(batch_answers, max_length=128)
                optimizer.zero_grad()
                outputs = self.forward(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    labels=targets["input_ids"]
                )
                loss = outputs.loss
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
                
            avg_train_loss = train_loss / (len(train_questions) // batch_size + 1)
            logger.info(f"Average training loss: {avg_train_loss:.4f}")
            
            if eval_data:
                self.model.eval()
                eval_loss = 0
                with torch.no_grad():
                    for i in range(0, len(eval_questions), batch_size):
                        batch_questions = eval_questions[i:i+batch_size]
                        batch_answers = eval_answers[i:i+batch_size]
                        inputs = self.encode(batch_questions)
                        targets = self.encode(batch_answers, max_length=128)
                        outputs = self.forward(
                            input_ids=inputs["input_ids"],
                            attention_mask=inputs["attention_mask"],
                            labels=targets["input_ids"]
                        )
                        eval_loss += outputs.loss.item()
                        
                avg_eval_loss = eval_loss / (len(eval_questions) // batch_size + 1)
                logger.info(f"Average evaluation loss: {avg_eval_loss:.4f}")
                
        torch.save(self.model.state_dict(), f"{output_dir}/qa_model.pt")
        self.tokenizer.save_pretrained(output_dir)
        logger.info(f"QA model saved to {output_dir}")
        
    def predict(self, question: str, context: str = None) -> str:
        self.model.eval()
        if context:
            input_text = f"context: {context} question: {question}"
        else:
            input_text = f"question: {question}"
            
        inputs = self.encode([input_text])
        
        with torch.no_grad():
            generated_ids = self.generate(
                inputs["input_ids"],
                inputs["attention_mask"]
            )
            
        answer = self.decode(generated_ids)[0]
        
        return answer
