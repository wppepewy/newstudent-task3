# Transformers Tasks 项目总结

## 项目概述

本项目是基于 transformers 库实现的多种 NLP 任务集合，参考了 [HarderThenHarder/transformers_tasks](https://github.com/HarderThenHarder/transformers_tasks) 项目的结构和功能。

## 已实现的功能

### 1. 文本分类 (text_classification)
- ✅ 基于BERT的文本分类实现
- ✅ 支持多分类和二分类任务
- ✅ 提供完整的训练和评估流程
- ✅ 支持模型保存和加载
- ✅ 提供预测接口

### 2. 文本匹配 (text_matching)
- ✅ 实现多种文本匹配算法
- ✅ 包括PointWise、DSSM、Sentence Bert、SimCSE等
- ✅ 支持监督学习和无监督学习
- ✅ 提供完整的训练流程

### 3. 信息抽取 (information_extraction)
- ✅ 实现通用信息抽取（UIE）模型
- ✅ 支持命名实体识别、关系抽取等任务
- ✅ 基于提示的信息抽取方法

### 4. Prompt任务 (prompt_tasks)
- ✅ 实现PET和p-tuning等方法
- ✅ 支持基于提示的NLP任务
- ✅ 提供完整的训练和推理流程

### 5. 强化学习 (rlhf)
- ✅ 实现RLHF相关任务
- ✅ 包括奖励模型训练和PPO训练
- ✅ 支持GPT-2等模型

### 6. 文本生成 (text_generation)
- ✅ 实现基于T5的文本生成模型
- ✅ 支持问答和填空等任务
- ✅ 提供完整的训练和推理流程

### 7. 大模型应用 (llm_application)
- ✅ 实现基于大模型的zero-shot任务
- ✅ 包括文本分类、文本匹配、信息抽取等
- ✅ 支持ChatGLM-6B等模型

### 8. 大模型训练 (llm_training)
- ✅ 实现大模型的训练相关任务
- ✅ 包括预训练、指令微调、奖励模型、强化学习等
- ✅ 支持ChatGLM-6B等模型

### 9. 工具类 (tools)
- ✅ 提供Tokenizer查看器等工具
- ✅ 支持词汇表分析和可视化
- ✅ 提供多种实用工具

## 项目结构

```
task3/
├── README.md                           # 项目主说明文件
├── requirements.txt                    # 依赖包列表
├── PROJECT_STRUCTURE.md               # 项目结构说明
├── SUMMARY.md                         # 项目总结
├── example_usage.py                   # 使用示例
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

## 主要特点

1. **模块化设计**：每个任务都有独立的模块，便于维护和扩展
2. **完整的流程**：从数据加载到模型训练再到预测，提供完整的流程
3. **多种模型支持**：支持BERT、T5、ChatGLM等多种预训练模型
4. **丰富的任务类型**：涵盖分类、匹配、抽取、生成等多种NLP任务
5. **易于使用**：提供详细的文档和使用示例
6. **可扩展性**：代码结构清晰，便于添加新的任务和模型

## 使用说明

1. **安装依赖**：
   ```bash
   pip install -r requirements.txt
   ```

2. **运行示例**：
   ```bash
   python example_usage.py
   ```

3. **查看文档**：
   - 查看各模块的README文件了解详细使用方法
   - 查看PROJECT_STRUCTURE.md了解项目结构

## 技术栈

- **深度学习框架**：PyTorch
- **NLP库**：Transformers
- **数据处理**：Pandas, NumPy
- **机器学习**：Scikit-learn
- **可视化**：Matplotlib, Seaborn
- **其他工具**：TQDM, TensorBoard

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

## 未来计划

1. **添加更多模型**：支持更多预训练模型
2. **优化性能**：提高训练和推理效率
3. **增加测试**：添加单元测试和集成测试
4. **完善文档**：添加更多使用示例和教程
5. **社区贡献**：欢迎社区贡献代码和想法

## 许可证

MIT License

## 致谢

感谢 [HarderThenHarder/transformers_tasks](https://github.com/HarderThenHarder/transformers_tasks) 项目的启发和参考。
