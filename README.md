# Transformers Tasks

基于 transformers 库实现的多种 NLP 任务集合。

## 项目简介

huggingface transformers 是一个非常棒的开源框架，支持非常方便的加载/训练 transformer 模型。该项目集成了多种主流的NLP任务，你可以找到对应的任务，将代码中的`训练数据集`更换成`你自己任务下的数据集`从而训练一个符合你自己任务下的模型。

## 已实现的任务

### 1. 文本匹配（Text Matching）
计算文本间的相似度，多用于：`搜索召回`、`文本检索`、`蕴含识别` 等任务。

- **监督学习**：
  - PointWise（单塔）
  - DSSM（双塔）
  - Sentence Bert（双塔）
- **无监督学习**：
  - SimCSE

### 2. 信息抽取（Information Extraction）
在给定的文本段落中抽取目标信息，多用于：`命名实体识别（NER）`，`实体关系抽取（RE）` 等任务。

- 通用信息抽取（Universe Information Extraction, UIE）

### 3. Prompt任务（Prompt Tasks）
通过设计提示（prompt）模板，实现使用更少量的数据在预训练模型（Pretrained Model）上得到更好的效果。

- PET（基于人工定义 prompt pattern 的方法）
- p-tuning（机器自动学习 prompt pattern 的方法）

### 4. 文本分类（Text Classification）
对给定文本进行分类，多用于：`情感识别`，`文章分类识别` 等任务。

- BERT-CLS（基于 BERT 的分类器）

### 5. 强化学习 & 语言模型（Reinforcement Learning & Language Model）
RLHF（Reinforcement Learning from Human Feedback）通过人类的反馈，将强化学习（RL）用于更新语言生成模型（LM）。

- RLHF（Reward Model 训练，PPO 更新 GPT2）

### 6. 文本生成（Text Generation）
文本生成（NLG），通常用于：`小说续写`，`智能问答`，`对话机器人` 等任务。

- 中文问答模型（T5-Based）
- Filling 模型（T5-Based）

### 7. 大模型应用（LLM Application）
构建大模型（LLM）zero-shot 解决多种任务所需的 prompt pattern(s)。

- 文本分类（chatglm-6b-Based）
- 文本匹配（chatglm-6b-Based）
- 信息抽取（chatglm-6b-Based）
- 大模型性格测试（LLMs MBTI）

### 8. 大模型训练（LLM Training）
大模型训练相关，涵盖预训练，指令微调，奖励模型，强化学习。

- ChatGLM-6B Finetune
- 从零开始训练大模型

### 9. 工具类（Tools）
一些常用工具集合。

- Tokenizer Viewer

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用说明

每个任务都有独立的目录，包含相应的实现代码和使用说明。请查看具体任务的README文件了解详细使用方法。

## 项目结构

```
task3/
├── README.md                    # 项目主说明文件
├── requirements.txt             # 依赖包列表
├── text_classification/         # 文本分类任务
├── text_matching/              # 文本匹配任务
├── information_extraction/     # 信息抽取任务
├── prompt_tasks/               # Prompt任务
├── rlhf/                       # 强化学习任务
├── text_generation/            # 文本生成任务
├── llm_application/            # 大模型应用
├── llm_training/               # 大模型训练
└── tools/                      # 工具类
```

## 贡献

欢迎提交Issue和Pull Request来改进这个项目。

## 许可证

MIT License
