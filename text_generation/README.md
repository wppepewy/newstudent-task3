# 文本生成任务

实现基于T5的文本生成模型，支持问答和填空等任务。

## 功能特点

- **中文问答模型**：基于T5的中文问答生成
- **Filling模型**：基于T5的文本填空生成
- 支持多种生成任务
- 提供完整的训练和推理流程

## 使用方法

### 1. 问答模型训练

```bash
python train_qa.py --model_name t5-base --data_path data.json --output_dir ./output
```

### 2. 填空模型训练

```bash
python train_filling.py --model_name t5-base --data_path data.json --output_dir ./output
```

## 数据格式

### 问答数据格式

JSON格式，包含以下字段：
```json
{
    "question": "问题",
    "answer": "答案",
    "context": "上下文（可选）"
}
```

### 填空数据格式

JSON格式，包含以下字段：
```json
{
    "text": "原始文本",
    "masked_text": "带掩码的文本",
    "target": "目标文本"
}
```

## 示例

```python
from text_generation.qa_model import QAModel

# 问答模型
qa_model = QAModel("t5-base")
qa_model.train("train.json", "eval.json")
```

## 文件结构
```
text_generation/
├── __init__.py
├── README.md
└── qa_model.py
```
