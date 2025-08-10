#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Transformers Tasks 项目使用示例

这个文件展示了如何使用项目中的各个模块进行NLP任务。
"""

import os
import pandas as pd
import json
from typing import List, Dict, Any

def create_sample_data():
    """创建示例数据"""
    
    # 创建文本分类示例数据
    classification_data = [
        {"text": "这部电影很棒，我很喜欢！", "label": 1},
        {"text": "这个产品太差了，不推荐购买。", "label": 0},
        {"text": "今天天气不错，心情很好。", "label": 1},
        {"text": "服务态度很差，体验不好。", "label": 0},
        {"text": "这个餐厅的菜很好吃。", "label": 1},
        {"text": "价格太贵了，性价比不高。", "label": 0},
        {"text": "学习效果很好，老师很专业。", "label": 1},
        {"text": "课程内容枯燥，没有收获。", "label": 0}
    ]
    
    # 保存文本分类数据
    df = pd.DataFrame(classification_data)
    os.makedirs("sample_data", exist_ok=True)
    df.to_csv("sample_data/classification_data.csv", index=False)
    
    # 创建文本匹配示例数据
    matching_data = [
        {"text1": "今天天气很好", "text2": "今天天气不错", "label": 1},
        {"text1": "我喜欢看电影", "text2": "我不喜欢看电影", "label": 0},
        {"text1": "这个产品很好用", "text2": "这个产品不错", "label": 1},
        {"text1": "价格太贵了", "text2": "价格很便宜", "label": 0}
    ]
    
    df_matching = pd.DataFrame(matching_data)
    df_matching.to_csv("sample_data/matching_data.csv", index=False)
    
    # 创建问答示例数据
    qa_data = [
        {
            "question": "什么是人工智能？",
            "answer": "人工智能是计算机科学的一个分支，旨在创建能够执行通常需要人类智能的任务的系统。",
            "context": "人工智能技术"
        },
        {
            "question": "机器学习有哪些类型？",
            "answer": "机器学习主要分为监督学习、无监督学习和强化学习三种类型。",
            "context": "机器学习"
        }
    ]
    
    with open("sample_data/qa_data.json", "w", encoding="utf-8") as f:
        json.dump(qa_data, f, ensure_ascii=False, indent=2)
    
    print("示例数据已创建完成！")

def text_classification_example():
    """文本分类示例"""
    print("\n=== 文本分类示例 ===")
    
    try:
        from text_classification.trainer import TextClassificationTrainer
        
        # 初始化训练器
        trainer = TextClassificationTrainer(
            model_name="bert-base-chinese",
            num_labels=2,
            max_length=128
        )
        
        # 训练模型（如果数据存在）
        if os.path.exists("sample_data/classification_data.csv"):
            print("开始训练文本分类模型...")
            trainer.train(
                train_data="sample_data/classification_data.csv",
                output_dir="./output/classification",
                num_epochs=2,
                batch_size=4
            )
            
            # 预测
            test_texts = ["这个产品很好用", "服务态度很差"]
            predictions = trainer.predict(test_texts)
            print(f"预测结果: {predictions}")
        else:
            print("请先运行 create_sample_data() 创建示例数据")
            
    except ImportError as e:
        print(f"导入模块失败: {e}")
        print("请确保已安装所需依赖包")

def text_matching_example():
    """文本匹配示例"""
    print("\n=== 文本匹配示例 ===")
    
    try:
        from text_matching.models import PointWiseModel
        from text_matching.trainer import TextMatchingTrainer
        
        # 初始化模型和训练器
        model = PointWiseModel("bert-base-chinese")
        trainer = TextMatchingTrainer(model, "bert-base-chinese")
        
        if os.path.exists("sample_data/matching_data.csv"):
            print("开始训练文本匹配模型...")
            trainer.train(
                train_data_path="sample_data/matching_data.csv",
                output_dir="./output/matching",
                num_epochs=2,
                batch_size=4
            )
        else:
            print("请先运行 create_sample_data() 创建示例数据")
            
    except ImportError as e:
        print(f"导入模块失败: {e}")
        print("请确保已安装所需依赖包")

def qa_generation_example():
    """问答生成示例"""
    print("\n=== 问答生成示例 ===")
    
    try:
        from text_generation.qa_model import QAModel
        
        # 初始化问答模型
        qa_model = QAModel("t5-base")
        
        if os.path.exists("sample_data/qa_data.json"):
            print("开始训练问答模型...")
            qa_model.train(
                train_data_path="sample_data/qa_data.json",
                output_dir="./output/qa",
                num_epochs=2,
                batch_size=2
            )
            
            # 预测
            question = "什么是深度学习？"
            answer = qa_model.predict(question)
            print(f"问题: {question}")
            print(f"答案: {answer}")
        else:
            print("请先运行 create_sample_data() 创建示例数据")
            
    except ImportError as e:
        print(f"导入模块失败: {e}")
        print("请确保已安装所需依赖包")

def zero_shot_example():
    """Zero-shot分类示例"""
    print("\n=== Zero-shot分类示例 ===")
    
    try:
        from llm_application.zero_shot_classifier import ZeroShotClassifier
        
        # 初始化Zero-shot分类器
        classifier = ZeroShotClassifier("THUDM/chatglm-6b")
        
        # 分类示例
        text = "这部电影很棒，我很喜欢！"
        classes = ["正面", "负面", "中性"]
        
        result = classifier.classify(text, classes)
        print(f"文本: {text}")
        print(f"分类结果: {result['prediction']}")
        
    except ImportError as e:
        print(f"导入模块失败: {e}")
        print("请确保已安装所需依赖包")

def main():
    """主函数"""
    print("Transformers Tasks 项目使用示例")
    print("=" * 50)
    
    # 创建示例数据
    print("1. 创建示例数据...")
    create_sample_data()
    
    # 运行各个示例
    text_classification_example()
    text_matching_example()
    qa_generation_example()
    zero_shot_example()
    
    print("\n示例运行完成！")
    print("请查看 output/ 目录下的训练结果")

if __name__ == "__main__":
    main()
