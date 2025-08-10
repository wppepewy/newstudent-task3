# 文本分类任务

基于BERT的文本分类实现，支持多种分类任务如情感分析、主题分类等。

## 功能特点

- 支持BERT、RoBERTa等多种预训练模型
- 支持多分类和二分类任务
- 提供完整的训练和评估流程
- 支持模型保存和加载
- 提供预测接口

## 使用方法

### 1. 准备数据

数据格式应为CSV文件，包含以下列：
- `text`: 文本内容
- `label`: 标签（数字或字符串）

### 2. 训练模型

```bash
python train.py --model_name bert-base-chinese --data_path data.csv --output_dir ./output
```

### 3. 预测

```bash
python predict.py --model_path ./output --text "这是一个测试文本"
```

## 参数说明

- `--model_name`: 预训练模型名称
- `--data_path`: 训练数据路径
- `--output_dir`: 模型输出目录
- `--num_epochs`: 训练轮数
- `--batch_size`: 批次大小
- `--learning_rate`: 学习率
- `--max_length`: 最大序列长度

## 示例

```python
from text_classification.trainer import TextClassificationTrainer

# 初始化训练器
trainer = TextClassificationTrainer(
    model_name="bert-base-chinese",
    num_labels=3
)

# 训练模型
trainer.train(
    train_data="train.csv",
    eval_data="eval.csv",
    output_dir="./output"
)
```

## 文件结构

```
text_classification/
├── __init__.py           # 模块初始化文件
├── README.md            # 说明文档
├── trainer.py           # 训练器类
├── train.py             # 训练脚本
└── predict.py           # 预测脚本
```
