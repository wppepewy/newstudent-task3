# 强化学习任务

实现RLHF（Reinforcement Learning from Human Feedback）相关任务。

## 功能特点

- **奖励模型训练**：基于人类反馈训练奖励模型
- **PPO训练**：使用PPO算法训练语言模型
- 支持GPT-2等模型
- 提供完整的训练流程

## 使用方法

### 1. 奖励模型训练

```bash
python train_reward_model.py --model_name gpt2 --data_path data.json --output_dir ./output
```

### 2. PPO训练

```bash
python train_ppo.py --model_name gpt2 --reward_model_path ./reward_model --data_path data.json --output_dir ./output
```

## 数据格式

### 奖励模型训练数据格式

JSON格式，包含以下字段：
```json
{
    "prompt": "输入提示",
    "chosen": "选择的回答",
    "rejected": "拒绝的回答"
}
```

### PPO训练数据格式

JSON格式，包含以下字段：
```json
{
    "prompt": "输入提示",
    "response": "回答"
}
```

## 示例

```python
from rlhf.reward_model import RewardModel

# 训练奖励模型
reward_model = RewardModel("gpt2")
reward_model.train("train.json", "eval.json")
```

## 文件结构
```
rlhf/
├── __init__.py
├── README.md
└── reward_model.py
```
