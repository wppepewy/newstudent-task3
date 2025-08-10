import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
import json
import re
from typing import List, Dict, Any
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class UIEModel(nn.Module):
    """通用信息抽取模型"""
    
    def __init__(self, model_name="uie-base"):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        
        # 如果tokenizer没有pad_token，设置为eos_token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        
    def encode(self, text: str, schema: List[str]) -> Dict[str, torch.Tensor]:
        """
        编码输入文本和schema
        
        Args:
            text: 输入文本
            schema: schema列表
            
        Returns:
            编码后的输入
        """
        # 构建prompt
        prompt = self._build_prompt(text, schema)
        
        # Tokenize
        inputs = self.tokenizer(
            prompt,
            truncation=True,
            padding=True,
            max_length=512,
            return_tensors="pt"
        )
        
        return {k: v.to(self.device) for k, v in inputs.items()}
    
    def _build_prompt(self, text: str, schema: List[str]) -> str:
        """
        构建prompt
        
        Args:
            text: 输入文本
            schema: schema列表
            
        Returns:
            构建的prompt
        """
        schema_str = ", ".join(schema)
        prompt = f"文本：{text}\n抽取：{schema_str}"
        return prompt
    
    def predict(self, text: str, schema: List[str]) -> List[Dict[str, Any]]:
        """
        预测信息抽取结果
        
        Args:
            text: 输入文本
            schema: schema列表
            
        Returns:
            抽取结果列表
        """
        self.model.eval()
        
        # 编码输入
        inputs = self.encode(text, schema)
        
        # 预测
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            
            # 解码结果
            predictions = self._decode_predictions(logits, text, schema)
            
        return predictions
    
    def _decode_predictions(self, logits: torch.Tensor, text: str, schema: List[str]) -> List[Dict[str, Any]]:
        """
        解码预测结果
        
        Args:
            logits: 模型输出的logits
            text: 原始文本
            schema: schema列表
            
        Returns:
            解码后的结果
        """
        # 这里需要根据具体的UIE模型实现解码逻辑
        # 简化版本，实际实现需要根据具体的模型结构
        predictions = []
        
        # 示例解码逻辑
        for i, schema_item in enumerate(schema):
            # 这里应该根据logits解码出具体的实体或关系
            # 简化处理
            prediction = {
                "text": text,
                "schema": schema_item,
                "result": []
            }
            predictions.append(prediction)
            
        return predictions
    
    def train(self, train_data_path: str, eval_data_path: str = None, 
              output_dir: str = "./output", num_epochs: int = 3, 
              batch_size: int = 16, learning_rate: float = 2e-5):
        """
        训练模型
        
        Args:
            train_data_path: 训练数据路径
            eval_data_path: 验证数据路径
            output_dir: 输出目录
            num_epochs: 训练轮数
            batch_size: 批次大小
            learning_rate: 学习率
        """
        # 加载数据
        train_data = self._load_data(train_data_path)
        eval_data = self._load_data(eval_data_path) if eval_data_path else None
        
        # 训练逻辑
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate)
        criterion = nn.CrossEntropyLoss()
        
        for epoch in range(num_epochs):
            logger.info(f"Epoch {epoch+1}/{num_epochs}")
            
            # 训练阶段
            self.model.train()
            train_loss = 0
            
            for batch in train_data:
                optimizer.zero_grad()
                
                # 这里需要根据具体的数据格式实现训练逻辑
                # 简化版本
                loss = torch.tensor(0.0, device=self.device)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            avg_train_loss = train_loss / len(train_data)
            logger.info(f"Average training loss: {avg_train_loss:.4f}")
            
            # 验证阶段
            if eval_data:
                self.model.eval()
                eval_loss = 0
                
                with torch.no_grad():
                    for batch in eval_data:
                        # 验证逻辑
                        loss = torch.tensor(0.0, device=self.device)
                        eval_loss += loss.item()
                
                avg_eval_loss = eval_loss / len(eval_data)
                logger.info(f"Average evaluation loss: {avg_eval_loss:.4f}")
                
        # 保存模型
        torch.save(self.model.state_dict(), f"{output_dir}/model.pt")
        self.tokenizer.save_pretrained(output_dir)
        logger.info(f"Model saved to {output_dir}")
    
    def _load_data(self, data_path: str) -> List[Dict[str, Any]]:
        """
        加载数据
        
        Args:
            data_path: 数据文件路径
            
        Returns:
            加载的数据
        """
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data
