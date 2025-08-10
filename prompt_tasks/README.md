# Prompt任务

实现基于提示的NLP任务，包括PET和p-tuning等方法。

## 功能特点

- **PET（Pattern-Exploiting Training）**：基于人工定义prompt pattern的方法
- **p-tuning**：机器自动学习prompt pattern的方法
- 支持多种NLP任务
- 提供完整的训练和推理流程

## 使用方法

### 1. PET训练

```bash
python train_pet.py --model_name bert-base-chinese --data_path data.csv --output_dir ./output
```

### 2. p-tuning训练

```bash
python train_ptuning.py --model_name bert-base-chinese --data_path data.csv --output_dir ./output
```

## 数据格式

### 训练数据格式

CSV文件应包含以下列：
- `text`: 文本内容
- `label`: 标签

### Prompt模板格式

```json
{
    "pattern": "这是一个{text}的例子",
    "verbalizer": {
        "0": "负面",
        "1": "正面"
    }
}
```

## 示例

```python
from prompt_tasks.pet_model import PETModel

# PET模型
pet_model = PETModel("bert-base-chinese")
pet_model.train("train.csv", "eval.csv")
```

## 文件结构
```
prompt_tasks/
├── __init__.py
├── README.md
└── pet_model.py
```
