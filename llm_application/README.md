# 大模型应用

实现基于大模型的zero-shot任务，包括文本分类、文本匹配、信息抽取等。

## 功能特点

- **Zero-shot文本分类**：基于ChatGLM-6B的文本分类
- **Zero-shot文本匹配**：基于ChatGLM-6B的文本匹配
- **Zero-shot信息抽取**：基于ChatGLM-6B的信息抽取
- **大模型性格测试**：LLMs MBTI测试

## 使用方法

### 1. Zero-shot文本分类

```bash
python zero_shot_classification.py --model_name THUDM/chatglm-6b --text "文本内容" --classes "类别1,类别2,类别3"
```

### 2. Zero-shot文本匹配

```bash
python zero_shot_matching.py --model_name THUDM/chatglm-6b --text1 "文本1" --text2 "文本2"
```

### 3. Zero-shot信息抽取

```bash
python zero_shot_extraction.py --model_name THUDM/chatglm-6b --text "文本内容" --schema "实体类型1,实体类型2"
```

### 4. 大模型性格测试

```bash
python llms_mbti.py --model_name THUDM/chatglm-6b
```

## 示例

```python
from llm_application.zero_shot_classifier import ZeroShotClassifier

# Zero-shot文本分类
classifier = ZeroShotClassifier("THUDM/chatglm-6b")
result = classifier.classify("这是一个测试文本", ["正面", "负面", "中性"])
```

## 文件结构
```
llm_application/
├── __init__.py
├── README.md
└── zero_shot_classifier.py
```
