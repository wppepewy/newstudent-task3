#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
from trainer import TextClassificationTrainer

def main():
    parser = argparse.ArgumentParser(description="文本分类训练脚本")
    parser.add_argument("--model_name", type=str, default="bert-base-chinese", 
                       help="预训练模型名称")
    parser.add_argument("--data_path", type=str, required=True,
                       help="训练数据路径")
    parser.add_argument("--output_dir", type=str, default="./output",
                       help="模型输出目录")
    parser.add_argument("--num_epochs", type=int, default=3,
                       help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=16,
                       help="批次大小")
    parser.add_argument("--learning_rate", type=float, default=2e-5,
                       help="学习率")
    parser.add_argument("--max_length", type=int, default=512,
                       help="最大序列长度")
    parser.add_argument("--num_labels", type=int, default=2,
                       help="标签数量")
    
    args = parser.parse_args()
    
    # 创建训练器
    trainer = TextClassificationTrainer(
        model_name=args.model_name,
        num_labels=args.num_labels,
        max_length=args.max_length
    )
    
    # 开始训练
    trainer.train(
        train_data=args.data_path,
        output_dir=args.output_dir,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate
    )

if __name__ == "__main__":
    main()
