import os
import torch
import numpy as np
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification,
    TrainingArguments, 
    Trainer,
    DataCollatorWithPadding
)
from datasets import Dataset
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TextClassificationTrainer:
    """文本分类训练器"""
    
    def __init__(
        self,
        model_name: str = "bert-base-chinese",
        num_labels: int = 2,
        max_length: int = 512,
        device: str = None
    ):
        """
        初始化训练器
        
        Args:
            model_name: 预训练模型名称
            num_labels: 标签数量
            max_length: 最大序列长度
            device: 设备类型
        """
        self.model_name = model_name
        self.num_labels = num_labels
        self.max_length = max_length
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        
        # 初始化tokenizer和模型
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, 
            num_labels=num_labels
        )
        
        # 如果tokenizer没有pad_token，设置为eos_token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        self.model.to(self.device)
        
    def preprocess_data(self, texts, labels=None):
        """
        预处理数据
        
        Args:
            texts: 文本列表
            labels: 标签列表（可选）
            
        Returns:
            处理后的数据集
        """
        # Tokenize texts
        tokenized = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        
        # 创建数据集
        dataset_dict = {
            "input_ids": tokenized["input_ids"],
            "attention_mask": tokenized["attention_mask"]
        }
        
        if labels is not None:
            dataset_dict["labels"] = labels
            
        return Dataset.from_dict(dataset_dict)
    
    def load_data(self, data_path: str):
        """
        加载数据
        
        Args:
            data_path: 数据文件路径
            
        Returns:
            训练和验证数据集
        """
        # 读取CSV文件
        df = pd.read_csv(data_path)
        
        # 确保必要的列存在
        if "text" not in df.columns or "label" not in df.columns:
            raise ValueError("数据文件必须包含'text'和'label'列")
        
        # 处理标签
        if df["label"].dtype == "object":
            # 如果是字符串标签，转换为数字
            unique_labels = df["label"].unique()
            label_to_id = {label: i for i, label in enumerate(unique_labels)}
            df["label"] = df["label"].map(label_to_id)
        
        # 分割数据
        train_size = int(0.8 * len(df))
        train_df = df[:train_size]
        eval_df = df[train_size:]
        
        # 预处理数据
        train_dataset = self.preprocess_data(
            train_df["text"].tolist(),
            train_df["label"].tolist()
        )
        eval_dataset = self.preprocess_data(
            eval_df["text"].tolist(),
            eval_df["label"].tolist()
        )
        
        return train_dataset, eval_dataset
    
    def compute_metrics(self, pred):
        """
        计算评估指标
        
        Args:
            pred: 预测结果
            
        Returns:
            评估指标字典
        """
        labels = pred.label_ids
        preds = pred.predictions.argmax(-1)
        precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='weighted')
        acc = accuracy_score(labels, preds)
        return {
            'accuracy': acc,
            'f1': f1,
            'precision': precision,
            'recall': recall
        }
    
    def train(
        self,
        train_data: str,
        eval_data: str = None,
        output_dir: str = "./output",
        num_epochs: int = 3,
        batch_size: int = 16,
        learning_rate: float = 2e-5,
        warmup_steps: int = 500,
        logging_steps: int = 100,
        save_steps: int = 1000,
        eval_steps: int = 1000
    ):
        """
        训练模型
        
        Args:
            train_data: 训练数据路径
            eval_data: 验证数据路径（可选）
            output_dir: 输出目录
            num_epochs: 训练轮数
            batch_size: 批次大小
            learning_rate: 学习率
            warmup_steps: 预热步数
            logging_steps: 日志步数
            save_steps: 保存步数
            eval_steps: 评估步数
        """
        # 加载数据
        if eval_data:
            train_dataset, eval_dataset = self.load_data(train_data), self.load_data(eval_data)
        else:
            train_dataset, eval_dataset = self.load_data(train_data)
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        # 训练参数
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=num_epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            learning_rate=learning_rate,
            warmup_steps=warmup_steps,
            logging_steps=logging_steps,
            save_steps=save_steps,
            eval_steps=eval_steps,
            evaluation_strategy="steps",
            save_strategy="steps",
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            greater_is_better=True,
            report_to=None,  # 禁用wandb
        )
        
        # 数据收集器
        data_collator = DataCollatorWithPadding(tokenizer=self.tokenizer)
        
        # 创建训练器
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=self.tokenizer,
            data_collator=data_collator,
            compute_metrics=self.compute_metrics,
        )
        
        # 开始训练
        logger.info("开始训练...")
        trainer.train()
        
        # 保存模型
        trainer.save_model()
        self.tokenizer.save_pretrained(output_dir)
        
        logger.info(f"模型已保存到 {output_dir}")
        
        # 评估模型
        logger.info("评估模型...")
        eval_results = trainer.evaluate()
        logger.info(f"评估结果: {eval_results}")
        
        return trainer
    
    def predict(self, texts: list, model_path: str = None):
        """
        预测文本标签
        
        Args:
            texts: 文本列表
            model_path: 模型路径（可选）
            
        Returns:
            预测结果
        """
        if model_path:
            # 加载保存的模型
            self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)
            self.model.to(self.device)
        
        # 预处理数据
        dataset = self.preprocess_data(texts)
        
        # 预测
        self.model.eval()
        predictions = []
        
        with torch.no_grad():
            for i in range(0, len(dataset), 32):
                batch = dataset[i:i+32]
                inputs = {
                    "input_ids": torch.tensor(batch["input_ids"]).to(self.device),
                    "attention_mask": torch.tensor(batch["attention_mask"]).to(self.device)
                }
                
                outputs = self.model(**inputs)
                logits = outputs.logits
                preds = torch.argmax(logits, dim=-1)
                predictions.extend(preds.cpu().numpy())
        
        return predictions
