import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import logging
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TextMatchingDataset(Dataset):
    """文本匹配数据集"""
    
    def __init__(self, texts1, texts2, labels=None, tokenizer=None, max_length=512):
        self.texts1 = texts1
        self.texts2 = texts2
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.texts1)
        
    def __getitem__(self, idx):
        text1 = str(self.texts1[idx])
        text2 = str(self.texts2[idx])
        
        # Tokenize
        encoding1 = self.tokenizer(
            text1,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        encoding2 = self.tokenizer(
            text2,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        item = {
            'input_ids1': encoding1['input_ids'].squeeze(),
            'attention_mask1': encoding1['attention_mask'].squeeze(),
            'input_ids2': encoding2['input_ids'].squeeze(),
            'attention_mask2': encoding2['attention_mask'].squeeze(),
        }
        
        if self.labels is not None:
            item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
            
        return item

class TextMatchingTrainer:
    """文本匹配训练器"""
    
    def __init__(self, model, model_name="bert-base-chinese", device=None):
        self.model = model
        self.model_name = model_name
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # 如果tokenizer没有pad_token，设置为eos_token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        self.model.to(self.device)
        
    def load_data(self, data_path):
        """加载数据"""
        df = pd.read_csv(data_path)
        
        if "text1" not in df.columns or "text2" not in df.columns:
            raise ValueError("数据文件必须包含'text1'和'text2'列")
            
        texts1 = df["text1"].tolist()
        texts2 = df["text2"].tolist()
        labels = df["label"].tolist() if "label" in df.columns else None
        
        return texts1, texts2, labels
        
    def create_dataloader(self, texts1, texts2, labels=None, batch_size=16, shuffle=True):
        """创建数据加载器"""
        dataset = TextMatchingDataset(
            texts1=texts1,
            texts2=texts2,
            labels=labels,
            tokenizer=self.tokenizer
        )
        
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
        
    def train(
        self,
        train_data_path,
        eval_data_path=None,
        output_dir="./output",
        num_epochs=3,
        batch_size=16,
        learning_rate=2e-5,
        warmup_steps=500
    ):
        """训练模型"""
        
        # 加载数据
        train_texts1, train_texts2, train_labels = self.load_data(train_data_path)
        
        if eval_data_path:
            eval_texts1, eval_texts2, eval_labels = self.load_data(eval_data_path)
        else:
            # 如果没有验证数据，从训练数据中分割
            split_idx = int(0.8 * len(train_texts1))
            eval_texts1 = train_texts1[split_idx:]
            eval_texts2 = train_texts2[split_idx:]
            eval_labels = train_labels[split_idx:] if train_labels else None
            train_texts1 = train_texts1[:split_idx]
            train_texts2 = train_texts2[:split_idx]
            train_labels = train_labels[:split_idx] if train_labels else None
            
        # 创建数据加载器
        train_dataloader = self.create_dataloader(
            train_texts1, train_texts2, train_labels, batch_size, shuffle=True
        )
        eval_dataloader = self.create_dataloader(
            eval_texts1, eval_texts2, eval_labels, batch_size, shuffle=False
        )
        
        # 优化器和损失函数
        optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate)
        criterion = nn.CrossEntropyLoss() if train_labels else nn.MSELoss()
        
        # 训练循环
        best_eval_loss = float('inf')
        
        for epoch in range(num_epochs):
            logger.info(f"Epoch {epoch+1}/{num_epochs}")
            
            # 训练阶段
            self.model.train()
            train_loss = 0
            train_steps = 0
            
            for batch in tqdm(train_dataloader, desc="Training"):
                # 移动数据到设备
                input_ids1 = batch['input_ids1'].to(self.device)
                attention_mask1 = batch['attention_mask1'].to(self.device)
                input_ids2 = batch['input_ids2'].to(self.device)
                attention_mask2 = batch['attention_mask2'].to(self.device)
                
                if 'labels' in batch:
                    labels = batch['labels'].to(self.device)
                
                # 前向传播
                optimizer.zero_grad()
                
                if isinstance(self.model, (PointWiseModel, SimCSEModel)):
                    outputs = self.model(input_ids1, attention_mask1, input_ids2, attention_mask2)
                else:
                    outputs = self.model(input_ids1, attention_mask1, input_ids2, attention_mask2)
                
                # 计算损失
                if 'labels' in batch:
                    loss = criterion(outputs, labels)
                else:
                    loss = outputs  # SimCSE直接返回损失
                
                # 反向传播
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                train_steps += 1
                
            avg_train_loss = train_loss / train_steps
            logger.info(f"Average training loss: {avg_train_loss:.4f}")
            
            # 评估阶段
            if eval_dataloader:
                self.model.eval()
                eval_loss = 0
                eval_steps = 0
                predictions = []
                true_labels = []
                
                with torch.no_grad():
                    for batch in tqdm(eval_dataloader, desc="Evaluation"):
                        input_ids1 = batch['input_ids1'].to(self.device)
                        attention_mask1 = batch['attention_mask1'].to(self.device)
                        input_ids2 = batch['input_ids2'].to(self.device)
                        attention_mask2 = batch['attention_mask2'].to(self.device)
                        
                        if 'labels' in batch:
                            labels = batch['labels'].to(self.device)
                        
                        outputs = self.model(input_ids1, attention_mask1, input_ids2, attention_mask2)
                        
                        if 'labels' in batch:
                            loss = criterion(outputs, labels)
                            eval_loss += loss.item()
                            
                            # 收集预测结果
                            if isinstance(outputs, torch.Tensor):
                                preds = torch.argmax(outputs, dim=-1)
                                predictions.extend(preds.cpu().numpy())
                                true_labels.extend(labels.cpu().numpy())
                        else:
                            eval_loss += outputs.item()
                        
                        eval_steps += 1
                
                avg_eval_loss = eval_loss / eval_steps
                logger.info(f"Average evaluation loss: {avg_eval_loss:.4f}")
                
                # 计算评估指标
                if predictions and true_labels:
                    accuracy = accuracy_score(true_labels, predictions)
                    precision, recall, f1, _ = precision_recall_fscore_support(
                        true_labels, predictions, average='weighted'
                    )
                    logger.info(f"Accuracy: {accuracy:.4f}")
                    logger.info(f"Precision: {precision:.4f}")
                    logger.info(f"Recall: {recall:.4f}")
                    logger.info(f"F1: {f1:.4f}")
                
                # 保存最佳模型
                if avg_eval_loss < best_eval_loss:
                    best_eval_loss = avg_eval_loss
                    torch.save(self.model.state_dict(), f"{output_dir}/best_model.pt")
                    logger.info(f"Best model saved with eval loss: {best_eval_loss:.4f}")
        
        # 保存最终模型
        torch.save(self.model.state_dict(), f"{output_dir}/final_model.pt")
        logger.info(f"Final model saved to {output_dir}")
        
    def predict(self, text1, text2, model_path=None):
        """预测文本匹配度"""
        if model_path:
            self.model.load_state_dict(torch.load(model_path))
            
        self.model.eval()
        
        # Tokenize
        encoding1 = self.tokenizer(
            text1,
            truncation=True,
            padding=True,
            max_length=512,
            return_tensors='pt'
        )
        
        encoding2 = self.tokenizer(
            text2,
            truncation=True,
            padding=True,
            max_length=512,
            return_tensors='pt'
        )
        
        # 移动到设备
        input_ids1 = encoding1['input_ids'].to(self.device)
        attention_mask1 = encoding1['attention_mask'].to(self.device)
        input_ids2 = encoding2['input_ids'].to(self.device)
        attention_mask2 = encoding2['attention_mask'].to(self.device)
        
        # 预测
        with torch.no_grad():
            if isinstance(self.model, (PointWiseModel, SimCSEModel)):
                outputs = self.model(input_ids1, attention_mask1, input_ids2, attention_mask2)
            else:
                outputs = self.model(input_ids1, attention_mask1, input_ids2, attention_mask2)
            
            if isinstance(outputs, torch.Tensor):
                if outputs.dim() > 1:
                    predictions = torch.softmax(outputs, dim=-1)
                    return predictions.cpu().numpy()
                else:
                    return outputs.cpu().numpy()
            else:
                return outputs
