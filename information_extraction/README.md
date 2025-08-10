# 信息抽取任务

实现通用信息抽取（UIE）模型，支持命名实体识别、关系抽取等多种信息抽取任务。

## 功能特点

- 支持多种信息抽取任务
- 基于提示的信息抽取方法
- 支持中文和英文
- 提供完整的训练和推理流程

## 使用方法

### 1. 训练模型

```bash
python train_uie.py --model_name uie-base --data_path data.json --output_dir ./output
```

### 2. 推理

```bash
python predict_uie.py --model_path ./output --text "文本内容" --schema "实体类型"
```

## 数据格式

### 训练数据格式

JSON格式，包含以下字段：
```json
{
    "text": "文本内容",
    "result_list": [
        {
            "text": "实体文本",
            "start": 0,
            "end": 2,
            "probability": 0.9
        }
    ]
}
```

### Schema格式

```json
{
    "实体类型": ["实体1", "实体2"],
    "关系类型": ["关系1", "关系2"]
}
```

## 示例

```python
from information_extraction.uie_model import UIEModel

# 初始化模型
model = UIEModel("uie-base")

# 训练模型
model.train("train.json", "eval.json")

# 预测
result = model.predict("文本内容", ["实体类型1", "实体类型2"])
print(result)
```

## 文件结构

```
information_extraction/
├── __init__.py           # 模块初始化文件
├── README.md            # 说明文档
└── uie_model.py         # UIE模型
```
