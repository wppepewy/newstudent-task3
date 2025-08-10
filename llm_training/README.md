# 大模型训练

实现大模型的训练相关任务，包括预训练、指令微调、奖励模型、强化学习等。

## 功能特点

- **ChatGLM-6B微调**：基于ChatGLM-6B的指令微调
- **从零开始训练大模型**：完整的预训练流程
- 支持多种训练策略
- 提供完整的训练流程

## 使用方法

### 1. ChatGLM-6B微调

```bash
python finetune_chatglm.py --model_name THUDM/chatglm-6b --data_path data.json --output_dir ./output
```

### 2. 从零开始训练大模型

```bash
python train_from_scratch.py --config config.json --data_path data.txt --output_dir ./output
```

## 数据格式

### 指令微调数据格式

JSON格式，包含以下字段：
```json
{
    "instruction": "指令",
    "input": "输入（可选）",
    "output": "输出"
}
```

### 预训练数据格式

纯文本格式，每行一个文档。

## 示例

```python
from llm_training.chatglm_finetuner import ChatGLMFineTuner

# ChatGLM-6B微调
finetuner = ChatGLMFineTuner("THUDM/chatglm-6b")
finetuner.finetune("train.json", "eval.json")
```

## 文件结构
```
llm_training/
├── __init__.py
├── README.md
└── chatglm_finetuner.py
```
