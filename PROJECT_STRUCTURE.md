# 项目结构说明

## 目录结构

```
task3/
├── README.md                           # 项目主说明文件
├── requirements.txt                    # 依赖包列表
├── PROJECT_STRUCTURE.md               # 项目结构说明
├── text_classification/               # 文本分类任务
│   ├── __init__.py
│   ├── README.md                      # 文本分类说明
│   ├── trainer.py                     # 文本分类训练器
│   ├── train.py                       # 训练脚本
│   └── predict.py                     # 预测脚本
├── text_matching/                     # 文本匹配任务
│   ├── __init__.py
│   ├── README.md                      # 文本匹配说明
│   ├── models.py                      # 文本匹配模型
│   └── trainer.py                     # 文本匹配训练器
├── information_extraction/            # 信息抽取任务
│   ├── __init__.py
│   ├── README.md                      # 信息抽取说明
│   └── uie_model.py                   # UIE模型
├── prompt_tasks/                      # Prompt任务
│   ├── __init__.py
│   ├── README.md                      # Prompt任务说明
│   └── pet_model.py                   # PET模型
├── rlhf/                              # 强化学习任务
│   ├── __init__.py
│   ├── README.md                      # 强化学习说明
│   └── reward_model.py                # 奖励模型
├── text_generation/                   # 文本生成任务
│   ├── __init__.py
│   ├── README.md                      # 文本生成说明
│   └── qa_model.py                    # 问答模型
├── llm_application/                   # 大模型应用
│   ├── __init__.py
│   ├── README.md                      # 大模型应用说明
│   └── zero_shot_classifier.py        # Zero-shot分类器
├── llm_training/                      # 大模型训练
│   ├── __init__.py
│   ├── README.md                      # 大模型训练说明
│   └── chatglm_finetuner.py           # ChatGLM微调器
└── tools/                             # 工具类
    ├── __init__.py
    └── tokenizer_viewer.py            # Tokenizer查看器
```

## 主要功能模块

### 1. 文本分类 (text_classification)
- 基于BERT的文本分类实现
- 支持多分类和二分类任务
- 提供完整的训练和评估流程

### 2. 文本匹配 (text_matching)
- 实现多种文本匹配算法
- 包括PointWise、DSSM、Sentence Bert、SimCSE等
- 支持监督学习和无监督学习

### 3. 信息抽取 (information_extraction)
- 实现通用信息抽取（UIE）模型
- 支持命名实体识别、关系抽取等任务
- 基于提示的信息抽取方法

### 4. Prompt任务 (prompt_tasks)
- 实现PET和p-tuning等方法
- 支持基于提示的NLP任务
- 提供完整的训练和推理流程

### 5. 强化学习 (rlhf)
- 实现RLHF相关任务
- 包括奖励模型训练和PPO训练
- 支持GPT-2等模型

### 6. 文本生成 (text_generation)
- 实现基于T5的文本生成模型
- 支持问答和填空等任务
- 提供完整的训练和推理流程

### 7. 大模型应用 (llm_application)
- 实现基于大模型的zero-shot任务
- 包括文本分类、文本匹配、信息抽取等
- 支持ChatGLM-6B等模型

### 8. 大模型训练 (llm_training)
- 实现大模型的训练相关任务
- 包括预训练、指令微调、奖励模型、强化学习等
- 支持ChatGLM-6B等模型

### 9. 工具类 (tools)
- 提供Tokenizer查看器等工具
- 支持词汇表分析和可视化
- 提供多种实用工具

## 使用说明

1. **安装依赖**：
   ```bash
   pip install -r requirements.txt
   ```

2. **选择任务**：
   - 根据具体需求选择相应的任务模块
   - 查看各模块的README文件了解详细使用方法

3. **准备数据**：
   - 按照各模块要求的数据格式准备数据
   - 确保数据质量和格式正确

4. **训练模型**：
   - 使用相应的训练脚本进行模型训练
   - 根据实际情况调整训练参数

5. **评估和预测**：
   - 使用评估脚本评估模型性能
   - 使用预测脚本进行实际预测

## 注意事项

1. **环境要求**：
   - Python 3.8+
   - PyTorch 1.9+
   - Transformers 4.20+

2. **硬件要求**：
   - 建议使用GPU进行训练
   - 根据模型大小调整显存要求

3. **数据格式**：
   - 严格按照各模块要求的数据格式准备数据
   - 确保数据编码格式正确（UTF-8）

4. **模型保存**：
   - 训练完成后会自动保存模型
   - 注意保存路径和磁盘空间

## 贡献指南

1. **代码规范**：
   - 遵循PEP 8代码规范
   - 添加适当的注释和文档

2. **测试**：
   - 添加单元测试
   - 确保代码质量

3. **文档**：
   - 更新README文件
   - 添加使用示例

## 许可证

MIT License
