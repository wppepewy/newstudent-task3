# 文本匹配任务

实现多种文本匹配算法，包括监督学习和无监督学习方法。

## 功能特点

- **监督学习**：
  - PointWise（单塔模型）
  - DSSM（双塔模型）
  - Sentence Bert（双塔模型）
- **无监督学习**：
  - SimCSE（对比学习）

## 使用方法

### 1. PointWise训练

```bash
python train_pointwise.py --model_name bert-base-chinese --data_path data.csv --output_dir ./output
```

### 2. DSSM训练

```bash
python train_dssm.py --model_name bert-base-chinese --data_path data.csv --output_dir ./output
```

### 3. Sentence Bert训练

```bash
python train_sentence_bert.py --model_name bert-base-chinese --data_path data.csv --output_dir ./output
```

### 4. SimCSE训练

```bash
python train_simcse.py --model_name bert-base-chinese --data_path data.csv --output_dir ./output
```

## 数据格式

### 监督学习数据格式

CSV文件应包含以下列：
- `text1`: 第一个文本
- `text2`: 第二个文本
- `label`: 标签（0表示不匹配，1表示匹配）

### 无监督学习数据格式

CSV文件应包含以下列：
- `text`: 文本内容

## 示例

```python
from text_matching.models import PointWiseModel, DSSMModel, SentenceBertModel, SimCSEModel
from text_matching.trainer import TextMatchingTrainer

# PointWise模型
model = PointWiseModel("bert-base-chinese")
trainer = TextMatchingTrainer(model, "bert-base-chinese")
trainer.train("train.csv", "eval.csv")

# DSSM模型
model = DSSMModel("bert-base-chinese")
trainer = TextMatchingTrainer(model, "bert-base-chinese")
trainer.train("train.csv", "eval.csv")

# Sentence Bert模型
model = SentenceBertModel("bert-base-chinese")
trainer = TextMatchingTrainer(model, "bert-base-chinese")
trainer.train("train.csv", "eval.csv")

# SimCSE模型
model = SimCSEModel("bert-base-chinese")
trainer = TextMatchingTrainer(model, "bert-base-chinese")
trainer.train("train.csv", "eval.csv")
```

## 文件结构

```
text_matching/
├── __init__.py           # 模块初始化文件
├── README.md            # 说明文档
├── models.py            # 文本匹配模型
└── trainer.py           # 文本匹配训练器
```
