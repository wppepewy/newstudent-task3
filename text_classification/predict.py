#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

def predict_text(text, model_path, max_length=512):
    """
    预测单个文本的标签
    
    Args:
        text: 输入文本
        model_path: 模型路径
        max_length: 最大序列长度
        
    Returns:
        预测的标签
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 加载模型和tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.to(device)
    
    # 如果tokenizer没有pad_token，设置为eos_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 预处理文本
    inputs = tokenizer(
        text,
        truncation=True,
        padding=True,
        max_length=max_length,
        return_tensors="pt"
    )
    
    # 移动到设备
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # 预测
    model.eval()
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        predictions = torch.argmax(logits, dim=-1)
    
    return predictions.cpu().numpy()[0]

def main():
    parser = argparse.ArgumentParser(description="文本分类预测脚本")
    parser.add_argument("--model_path", type=str, required=True,
                       help="模型路径")
    parser.add_argument("--text", type=str, required=True,
                       help="要预测的文本")
    parser.add_argument("--max_length", type=int, default=512,
                       help="最大序列长度")
    
    args = parser.parse_args()
    
    # 预测
    prediction = predict_text(args.text, args.model_path, args.max_length)
    print(f"预测标签: {prediction}")

if __name__ == "__main__":
    main()
