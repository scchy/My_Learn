
> 如何让智能体具备更强的推理能力?如何让智能体学会更好地使用工具?如何让智能体能够自我改进?


## 11.1 从LLM训练到Agentic RL 


### LLM训练全景
1. pretrain: $\mathcal{L}_{pretrain}=-\sum_{t=1}^{T} log P(x_t|x_1, x_2, ..., x_{t-1}; \theta)$
2. 后训练
   1. SFT(Supervised Fine-Tuning) 让模型学会遵循指令和对话格式: $\mathcal{L}_{SFT}=-\sum_{i=1}{N}log P(y_i|x_i;\theta)$
      1. 训练数据（prompt, completion）对
      2. SFT 的特点是数据量较小、需要人工标注、快速见效、主要学习任务格式和基本能力
   2. 奖励建模RM(Reward Model) SFT 后的模型虽然能遵循指令，但生成的回答质量参差不齐。我们需要一种方式来评估回答的质量，这就是奖励模型的作用。奖励模型的训练目标是学习人类的偏好：$\mathcal{L}=-\mathbb{E}[log \sigma{(r_{\phi}(x, y_w) - r_{\phi}(x,y_l))}]$
      1. 其中 $r_{\phi}(x,y)$ 是奖励模型，输入是(提示，回答)对，输出是质量分数; $y_w$ 是更好的回答(chosen)，$y_l$ 是更差的回答(rejected)，σ 是 sigmoid 函数，目标是让奖励模型给更好的回答更高的分数
      2. 训练数据是偏好对比数据，包含同一个问题的两个回答,一个更好(chosen),一个更差(rejected)。
   3. 强化学习微调，让他生成更好质量的回答
      1. 经典PPO: $J_{PPO} = \mathbb{E}_{x, y \sim \pi_\theta}[r_{\phi}(x, y) - \beta \cdot D_{KL}(\pi_\theta || \pi_{ref})  ]$
         1. 这个目标函数的含义是:最大化奖励，同时不要偏离原始模型太远
         2. $\pi_\theta$ 是当前策略，即语言模型; $\pi_{ref}$是参考策略，这个场景下可以是 SFT 模型

为了降低成本，研究者提出了 RLAIF(Reinforcement Learning from AI Feedback)[7]，用强大的 AI 模型(如 GPT-4)来替代人类标注员。RLAIF 的工作流程是:用 SFT 模型生成多个候选回答，用强大的 AI 模型对回答进行评分和排序，用 AI 的评分训练奖励模型，用奖励模型进行强化学习。实验表明，RLAIF 的效果接近甚至超过 RLHF，同时成本大幅降低


### Agentic RL的核心理念

传统的后训练(我们称之为 PBRFT: Preference-Based Reinforcement Fine-Tuning)主要关注单轮对话的质量优化:给定一个用户问题，模型生成一个回答，然后根据回答的质量获得奖励。这种方式适合优化对话助手，但对于需要多步推理、工具使用、长期规划的智能体任务来说，就显得力不从心了。

Agentic RL则是一种新的范式，它将 LLM 视为一个可学习的策略，嵌入在一个顺序决策循环中。在这个框架下，智能体需要在动态环境中与外部世界交互，执行多步行动来完成复杂任务，获得中间反馈来指导后续决策，优化长期累积奖励而非单步奖励。


从目标函数来看
- PBRFT: $\mathcal{J}_{PBRFT}(\theta)=\mathbb{E}_{s_0, y \sim \pi_\theta}[r(s_0, y)]$
- Agentic RL 最大化累计折扣奖励: $\mathcal{J}_{Agentic}(\theta)=\mathbb{E}_{\tau \sim \pi_\theta}\left[\sum_{t=0}^{T}\gamma^t r(s_t, a_t)\right]$


目标是赋予LLM智能体6大核心能力
- 推理 Reasoning
- 工具使用 Tool Use
- 基于 Memory
- 规划 planning
- 自我改进 Self-Improvement
- 感知 Perception


### Agentic RL设计

集成TRL (Transformer Reinforcement Learning)框架，模型选择Qwen3-0.6B。


```mermaid
flowchart TB
    subgraph API["统一接口层"]
        tool["RLTrainingTool<br/>rl_training_tool.py"]
        a1["action=load_dataset<br/>加载数据集"]
        a2["action=train<br/>训练模型"]
        a3["action=create_reward<br/>创建奖励函数"]
        a4["action=evaluate<br/>评估模型"]
        tool --> a1
        tool --> a2
        tool --> a3
        tool --> a4
    end

    subgraph TRAINER["训练器层"]
        sft["SFTTrainerWrapper<br/>监督微调"]
        grpo["GRPOTrainerWrapper<br/>强化学习"]
        lora["LoRA配置<br/>参数高效微调"]
    end

    subgraph DATA["数据集层"]
        gsm8k["GSM8KDataset<br/>数据集类"]
        sft_ds["create_sft_dataset<br/>SFT格式"]
        rl_ds["create_rl_dataset<br/>RL格式"]
    end

    subgraph REWARD["奖励函数层"]
        math["MathRewardFunction<br/>基类"]
        acc["AccuracyReward<br/>准确率奖励"]
        len["LengthPenaltyReward<br/>长度惩罚"]
        step["StepReward<br/>步骤奖励"]
    end

    a1 --> gsm8k
    a1 --> sft_ds
    a1 --> rl_ds
    a2 --> sft
    a2 --> grpo
    a2 --> lora
    a3 --> math
    a3 --> acc
    a3 --> len
    a3 --> step
    sft --> sft_ds
    grpo --> rl_ds

    style tool fill:#f4a6e8,stroke:#333
    style acc fill:#f4a6e8,stroke:#333
    style gsm8k fill:#ffffb3,stroke:#333
    style sft fill:#d9d2f7,stroke:#333
    style grpo fill:#c8f7c5,stroke:#333
```

- 数据集层
  - `GSM8KDataset`类
- 奖励函数层
  - 包含MathRewardFunction基类、AccuracyReward准确率奖励、LengthPenaltyReward长度惩罚、StepReward步骤奖励
- 训练器层
  - 包含SFTTrainerWrapper和GRPOTrainerWrapper，负责具体的训练逻辑和 LoRA 支持
- 统一接口层
  - RLTrainingTool统一训练工具，支持四种操作:`action="train"`(训练模型)、`action="load_dataset"`(加载数据集)、`action="create_reward"`(创建奖励函数)、`action="evaluate"`(评估模型)。

```python
import sys
import json

from hello_agents.tools import RLTrainingTool

# 创建RL训练工具
rl_tool = RLTrainingTool()

# 1. 快速测试:SFT训练(10个样本，1个epoch)
sft_result_str = rl_tool.run({
    "action": "train",
    "algorithm": "sft",
    "model_name": "Qwen/Qwen3-0.6B",
    "output_dir": "./models/quick_test_sft",
    "max_samples": 10,      # 只用10个样本快速测试
    "num_epochs": 1,        # 只训练1轮
    "batch_size": 2,
    "use_lora": True        # 使用LoRA加速训练
})

sft_result = json.loads(sft_result_str)
print(f"\n✓ SFT训练完成,模型保存在: {sft_result['output_dir']}")

# 2. GRPO训练(5个样本,1个epoch)
grpo_result_str = rl_tool.run({
    "action": "train",
    "algorithm": "grpo",
    "model_name": "Qwen/Qwen3-0.6B",  # 使用基础模型
    "output_dir": "./models/quick_test_grpo",
    "max_samples": 5,       # 只用5个样本快速测试
    "num_epochs": 1,
    "batch_size": 2,        # 必须能被num_generations(8)整除,使用2
    "use_lora": True
})

grpo_result = json.loads(grpo_result_str)
print(f"\n✓ GRPO训练完成,模型保存在: {grpo_result['output_dir']}")

# 3. 评估模型
eval_result_str = rl_tool.run({
    "action": "evaluate",
    "model_path": "./models/quick_test_grpo",
    "max_samples": 10,      # 在10个测试样本上评估
    "use_lora": True
})

eval_result = json.loads(eval_result_str)
print(f"\n✓ 评估完成:")
print(f"  - 准确率: {eval_result['accuracy']}")
print(f"  - 平均奖励: {eval_result['average_reward']}")
print(f"  - 测试样本数: {eval_result['num_samples']}")

print("\n" + "=" * 50)
print("🎉 恭喜!你已经完成了第一个Agentic RL模型的训练!")
print("=" * 50)
print(f"\n模型路径:")
print(f"  SFT模型: {sft_result['output_dir']}")
print(f"  GRPO模型: {grpo_result['output_dir']}")

```


## 11.2 数据集与奖励函数


### 11.2.1 GSM8K 数学推理数据集

高质量的小学数学应用题数据集。

表 11.2 GSM8K 数据集统计

| 属性 | 值 |
| --- | --- |
| 训练集大小 | 7,473 个问题 |
| 测试集大小 | 1,319 个问题 |
| 难度等级 | 小学数学（2-8年级） |
| 题型 | 应用题 |
| 推理步骤 | 2-8 步 |
| 答案类型 | 数值 |

典型格式：

```text
问题: Natalia sold clips to 48 of her friends in April, and then she sold half 
      as many clips in May. How many clips did Natalia sell altogether in April 
      and May?

答案: Natalia sold 48/2 = <<48/2=24>>24 clips in May.
      Natalia sold 48+24 = <<48+24=72>>72 clips altogether in April and May.
      #### 72

最终答案: 72

```
可以转换成2中格式
```mermaid
flowchart LR
    raw["原始格式<br/>question + answer"]
    raw --> sft["SFT格式<br/>prompt + completion"]
    raw --> rl["RL格式<br/>prompt + ground_truth"]
    sft --> sft_use["包含完整解题过程<br/>用于监督学习"]
    rl --> rl_use["只包含最终答案<br/>用于强化学习"]

    style raw fill:#dceefb,stroke:#333
    style sft fill:#fbe3f4,stroke:#333
    style rl fill:#e2fbd8,stroke:#333
```

SFT格式
```json
{
    "prompt": "<|im_start|>user\nNatalia sold clips to 48 of her friends...<|im_end|>\n<|im_start|>assistant\n",
    "completion": "Let me solve this step by step.\n\nStep 1: ...\n\nFinal Answer: 72<|im_end|>"
}
```



hello agent中加载 

```python
from hello_agents.tools import RLTrainingTool
import json

# 创建工具
rl_tool = RLTrainingTool()

# 1. 加载SFT格式数据集
sft_result = rl_tool.run({
    "action": "load_dataset",
    "format": "sft",
    "max_samples": 5  # 只加载5个样本查看
})
sft_data = json.loads(sft_result)

print(f"数据集大小: {sft_data['dataset_size']}")
print(f"数据格式: {sft_data['format']}")
print(f"样本字段: {sft_data['sample_keys']}")

# 2. 加载RL格式数据集
rl_result = rl_tool.run({
    "action": "load_dataset",
    "format": "rl",
    "max_samples": 5
})
rl_data = json.loads(rl_result)

print(f"数据集大小: {rl_data['dataset_size']}")
print(f"数据格式: {rl_data['format']}")
print(f"样本字段: {rl_data['sample_keys']}")
```

### 11.2.2 奖励函数设计

$$\mathcal{J}(\theta)=\mathbb{E}_{\tau \sim \pi_\theta}\left[\sum_{t=0}^{T} \gamma^t r(s_t, a_t)\right]$$

- 化简： $r(q, a) = f(a, a^\star)$
  - q是问题，a是模型生成的答案，$a^\star$ 是正确答案，f是评估函数

奖励函数的设计直接影响训练效果。好的奖励函数应该能清楚地定义什么是成功、能够提供梯度信号、不会产生过大的方差、容易调整和组合。糟糕的奖励函数可能只在任务结束时给奖励，中间步骤无反馈、存在奖励欺骗，使得智能体找到"作弊"方式获得高奖励、多个目标相互矛盾、方差过大，训练不收敛。


```mermaid
flowchart TB
    rw["奖励函数"]
    rw --> acc["AccuracyReward<br/>准确率奖励"]
    rw --> len["LengthPenaltyReward<br/>长度惩罚"]
    rw --> step["StepReward<br/>步骤奖励"]

    acc --> acc_rule["答案正确: +1<br/>答案错误: 0"]
    len --> len_rule["基于准确率<br/>惩罚过长回答"]
    step --> step_rule["基于准确率<br/>奖励清晰步骤"]

    subgraph COMBO["组合策略"]
        c1["准确率 + 长度惩罚<br/>鼓励简洁"]
        c2["准确率 + 步骤奖励<br/>鼓励详细推理"]
        c3["三者平衡<br/>全面优化"]
    end
    strategy["组合策略"] --> c1
    strategy --> c2
    strategy --> c3

    style rw fill:#f4a6e8,stroke:#333
    style acc fill:#b3b3ff,stroke:#333
    style len fill:#c8f7c5,stroke:#333
    style step fill:#f4a6e8,stroke:#333
    style strategy fill:#ffffb3,stroke:#333
```

1. 准确率奖励 $r_{acc}$ 
2. 长度惩罚: 生成简洁的回答，避免冗长啰嗦
   1. $r(a, a^\star, l) = r_{acc}(a, a^\star) - \alpha \cdot max(0, l-l_{tar})$
   2. $l_{tar}$目标长度
   3. $\alpha=0.0001$ 
   4. 只有在答案正确的情况下才应用长度惩罚，避免模型为了减少惩罚而生成错误的短答案
3. 步骤奖励： 模型生成清晰的推理步骤，提高可解释性
   1. $r_{step}(a, a^\star, s)=r_{acc}(a, a^\star) + \beta \cdot s$
   2. s 是检测到的推理步骤数量
   3.  $\beta=0.1$ 
   4.  只有在答案正确的情况下才给予步骤奖励。

三者平衡: $r=r_{acc}(a, a^\star) - \alpha \cdot max(0, l-l_{tar}) + \beta \cdot s$
 

| 奖励函数 | 优点 | 缺点 | 适用场景 |
| --- | --- | --- | --- |
| 准确率 | 简单直接 | 奖励稀疏 | 基础训练 |
| 长度惩罚 | 鼓励简洁 | 可能抑制推理 | 对话系统 |
| 步骤奖励 | 可解释性强 | 可能冗余 | 教育应用 |
| 组合奖励 | 全面优化 | 调参复杂 | 生产环境 |


## 11.3 SFT训练

监督微调(Supervised Fine-Tuning， SFT)是强化学习训练的第一步，也是最重要的基础。SFT 让模型学习任务的基本格式、对话模式和初步的推理能力。没有 SFT 的基础，直接进行强化学习往往会失败，因为模型连基本的输出格式都不会。

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

# 加载预训练模型
model_name = "Qwen/Qwen3-0.6B"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# 测试问题
question = """Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?"""

# 构造输入
prompt = f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
inputs = tokenizer(prompt, return_tensors="pt")

# 生成回答
outputs = model.generate(**inputs, max_new_tokens=200)
response = tokenizer.decode(outputs[0], skip_special_tokens=False)

print("预训练模型的回答:")
print(response)

```

### LoRA: 参数高效微调


$W^\prime = W + \Delta W$。 LoRA假设$\Delta W$ 可以分解为两个低秩矩阵的乘机：
$$\Delta W = BA$$
- $B \in \mathbb{R}^{d\times r}, A \in \mathbb{R}^{r\times k}, r << min(d, k)$ 是秩 rank
前向传播时，输出为： 
$$h = W_x + \Delta W_x = W_x + BAx$$

只训练BA。 参数量对比：
- 原模型参数：$d \times k$
- LoRA参数量为 $d\times r + r \times k=r(d+k)$。LoRA 参数量远小于原模型。


例如，对于 d=4096,k=4096,r=8 的情况，原模型参数量为 4096×4096=16,777,216 ，LoRA 参数量为 
8×(4096+4096)=65,536，参数量减少了 256 倍!


| 模型 | 全量参数 | LoRA参数(r=8) | 显存(全量) | 显存(LoRA) |
| --- | --- | --- | --- | --- |
| Qwen3-0.6B | 0.6B | 2.4M | 12GB | 4GB |
| Qwen3-1.5B | 1.5B | 6.0M | 24GB | 8GB |
| Qwen3-7B | 7B | 28M | 112GB | 28GB |


LoRA的关键参数包括： 秩序rank(r)， 控制LoRA矩阵的秩，越大表达能力越强，但参数量也越多，典型值为4~64，默认8；  
alpha($\alpha$) LoRA的缩放因子，实际更新为$\Delta W = \frac{\alpha}{r}BA$，控制LoRA的影响强度，典型值等于rank;  
目标模块(taget_modiles)，指定哪些层应用LoRA, 通常选择注意力层(q_proj, k_proj, v_proj, o_proj), 也可以包括MLP层（gate_proj, up_proj, down_proj）


### SFT训练实战

```python
import hello_agents.rl.trainers as _trainers_mod

_orig_sft_init = _trainers_mod.SFTTrainerWrapper.__init__

def _sft_init_bf16(self, config=None, dataset=None):
    if config is not None:
        config.use_fp16 = False
        config.use_bf16 = True
    _orig_sft_init(self, config=config, dataset=dataset)

_trainers_mod.SFTTrainerWrapper.__init__ = _sft_init_bf16
print("已强制 SFT 训练使用 bf16 混合精度")

from hello_agents.tools import RLTrainingTool

rl_tool = RLTrainingTool()
# modelscope进行数据下载
model_name = '/workspace/.cache/modelscope/models/Qwen--Qwen3-0.6B/snapshots/master'
data_name = '/workspace/.cache/modelscope/datasets/AI-ModelScope--gsm8k/snapshots/master'
# 完整SFT训练
result = rl_tool.run({
    "action": "train",
    "algorithm": "sft",

    # 模型配置
    "model_name": model_name,
    "dataset": data_name,
    "output_dir": "./models/sft_full",

    # 数据配置
    "max_samples": None,    # 使用全部数据(7473个样本)

    # 训练参数
    "num_epochs": 3,
    "batch_size": 8,
    "learning_rate": 5e-5,
    "warmup_ratio": 0.1,
    "weight_decay": 0.01,

    # LoRA配置
    "use_lora": True,
    "lora_rank": 16,        # 使用更大的rank
    "lora_alpha": 32,
    "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],

    # 其他配置
    "save_steps": 500,      # 每500步保存一次
    "logging_steps": 100,   # 每100步记录一次
    "eval_steps": 500,      # 每500步评估一次
})

print(f"训练完成! 模型保存在: {result['model_path']}")

```

```
============================================================
🚀 开始 SFT 训练
============================================================
📦 模型: Qwen/Qwen3-0.6B
📊 数据集: gsm8k
🔄 训练轮数: 3
💾 输出目录: ./models/sft_model
🎯 算法: SFT
📊 训练监控: tensorboard
============================================================

✅ 训练环境设置完成
   - 输出目录: ./models/sft_model
   - 随机种子: 42
   - 模型: Qwen/Qwen3-0.6B
📥 加载 GSM8K 数据集 (split=train)...
```


- 训练监控和调试
  - Loss: 应该逐渐下降，如果不下降肯呢个学习率太小或数据有问题，如果下降后又上升则可能是学习率太大或出现过拟合
  - Gradient Norm: 应该在0.1-10的合理范围，过大(>100)说明梯度爆炸需要降低学习率，过小(<0.01)说明梯度消失需要检查模型配置
  - Learning Rate: 应该按warmup策略变化，前10%步数线性增加，然后线性衰减到0 

- 常见的问题及解决方案:
  - 显存不足:可以减小batch_size 或 max_length， 使用梯度累积 或 更小的模型
  - 训练速度慢：增大batch_size, 减少logging频率，或使用混合精度训练
  - 损失不下降时：可以增大学习率，检查数据格式或增加训练轮数
  - 过拟合：增大 weight_decay, 减少训练轮数，或使用更多数据
    - weight_decay: 权重衰减，防止过拟合。默认 0.01，可以尝试 0.001-0.1。

### 模型评估

- 准确率（Accuary): 答案完全正确的比例，最直接的指标，范围 0-1，越高越好
- Average Reward: 所有样本的平均奖励，综合考虑准确率、长度、步骤等因素，范围取决于奖励函数设计
- Reasoning Quality: :推理过程的清晰度和逻辑性，需要人工评估或使用专门的评估模型

```python
from hello_agents.tools import RLTrainingTool

rl_tool = RLTrainingTool()

# 评估SFT模型
eval_result = rl_tool.run({
    "action": "evaluate",
    "model_path": "./models/sft_full",
    "dataset": data_name,
    "max_samples": 100,     # 在100个测试样本上评估
    "use_lora": True,
})

eval_data = json.loads(eval_result)
print(f"\n评估结果:")
print(f"  - 准确率: {eval_data['accuracy']}")
print(f"  - 平均奖励: {eval_data['average_reward']}")
print(f"  - 测试样本数: {eval_data['num_samples']}")

# 评估预训练模型(未经SFT)
base_result = rl_tool.run({
    "action": "evaluate",
    # 模型配置
    "model_path": "./models/sft_full",
    "dataset": data_name,
    "max_samples": 100,
    "use_lora": False,
})
base_data = json.loads(base_result)

# 评估SFT模型
sft_result = rl_tool.run({
    "action": "evaluate",
    "model_path": "./models/sft_full",
    "dataset": data_name,
    "max_samples": 100,
    "use_lora": True,
})
sft_data = json.loads(sft_result)

# 对比结果
print("模型对比:")
print(f"预训练模型准确率: {base_data['accuracy']}")
print(f"SFT模型准确率: {sft_data['accuracy']}")

```

## 11.4 GRPO 

### 从PPO到GRPO

PPO-clip: 
$$J_{PPO}(\theta)=\mathbb{E}_{s, a\sim \pi _\theta} \left[\min \left( \frac{\pi_\theta (a|s)}{\pi_{old}(a|s)} A(s, a), clip(\frac{\pi_\theta (a|s)}{\pi_{old}(a|s)}, 1-\epsilon, 1+\epsilon)A(s, a)  \right)  \right]$$

- $A(s,a)$是优势函数（Advantage）。可以用广义优势，也可以用Value Model：$A(s, a) = Q(s, a) - V(s) = r(s, a) + \gamma V(s^\prime) - V(s)$



GRPO的目标函数简化为：简化优势函数，不需要value Model。使用组内相对奖励，减少奖励方差

$$J_{GRPO}(\theta) = \mathbb{E}_{s, a\sim \pi _\theta} \left[ \frac{\pi_\theta (a|s)}{\pi_{ref}(a|s)}(r(s, a) - \overline{r}_{group})  \right] - \beta \cdot D_{KL}(\pi_\theta || \pi_{ref})$$

- $\overline{r}_{group}$ 是组内平均奖励
- $\beta$ 是KL散度惩罚函数


对于 LLM 训练，GRPO 是更好的选择，因为它更简单、更稳定、显存占用更低。


### GRPO训练实战

```python
from hello_agents.tools import RLTrainingTool

# 创建训练工具
rl_tool = RLTrainingTool()

# GRPO训练
result = rl_tool.run({
    # 训练配置
    "action": "train",
    "algorithm": "grpo",
    
    # 模型配置
    "model_name": "/dataset/scc/models/sft_full",  # 从SFT模型开始
    "dataset": data_name,
    "output_dir": "/dataset/scc/models/grpo_model",
    
    # 数据配置
    "max_samples": 100,     # 使用100个样本快速测试
    
    # 训练参数
    "num_epochs": 3,
    "batch_size": 4,
    "learning_rate": 1e-5,  # GRPO学习率通常比SFT小
    
    # GRPO特定参数
    "num_generations": 4,   # 每个问题生成4个答案
    "kl_coef": 0.05,        # KL散度惩罚系数
    
    # LoRA配置
    "use_lora": True,
    "lora_rank": 16,
    "lora_alpha": 32,
    
    # 奖励函数配置
    "reward_type": "combined",
    "reward_config": {
        "components": [
            {"type": "accuracy", "weight": 1.0},
            {"type": "length_penalty", "weight": 0.5, "target_length": 200},
            {"type": "step", "weight": 0.3, "step_bonus": 0.1}
        ]
    },
    
    # 其他配置
    "save_steps": 500,
    "logging_steps": 100,
})
 

print(f"\n✓ 训练完成!")
print(f"  - 模型保存路径: {result['model_path']}")
print(f"  - 训练样本数: {result['num_samples']}")
print(f"  - 训练轮数: {result['num_epochs']}")
print(f"  - 平均奖励: {result['average_reward']:.4f}")


```


### GRPO 训练过程解析

GRPO 的训练循环包括以下步骤:

1. 采样阶段:对于每个问题，使用当前策略生成多个答案(num_generations个)。这些答案构成一个"组"，用于计算相对奖励。
2. 奖励计算:对每个生成的答案计算奖励 $r_i$。奖励可以是准确率、长度惩罚、步骤奖励或它们的组合。
3. 相对奖励:计算组内平均奖励 $\overline{r} = 1/N \sum_{i=1}^N r_i$，然后计算相对奖励$\hat{r_i}=r_i-\overline{r}$ 。这样做的好处是减少奖励方差，使训练更稳定。
4. 策略更新:使用相对奖励更新策略，同时添加 KL 散度惩罚，防止策略偏离参考模型太远。
5. 重复:重复上述步骤，直到完成所有训练轮次。


```text
# 假设我们有一个问题
question = "What is 48 + 24?"

# 生成4个答案
answers = [
    "48 + 24 = 72. Final Answer: 72",      # 正确
    "48 + 24 = 72. Final Answer: 72",      # 正确
    "48 + 24 = 70. Final Answer: 70",      # 错误
    "Let me think... 72. Final Answer: 72" # 正确但冗长
]

# 计算奖励(假设使用准确率 + 长度惩罚)
rewards = [1.0, 1.0, 0.0, 0.8]  # 第4个答案因为冗长被惩罚

# 计算组内平均奖励
avg_reward = (1.0 + 1.0 + 0.0 + 0.8) / 4 = 0.7

# 计算相对奖励
relative_rewards = [
    1.0 - 0.7 = 0.3,   # 正确且简洁,相对奖励为正
    1.0 - 0.7 = 0.3,   # 正确且简洁,相对奖励为正
    0.0 - 0.7 = -0.7,  # 错误,相对奖励为负
    0.8 - 0.7 = 0.1    # 正确但冗长,相对奖励较小
]

# 策略更新:增加前两个答案的概率,减少第三个答案的概率

```

实际应用的时候，计算每个Token的KL散度，然后求和

$$D_{KL}=\sum_{i=1}^T log \frac{\pi_\theta (a_t|s, a_{\lt t})}{\pi_{ref}(a|s, a_{\lt t})}$$

kl_coef (β) 的选择很重要:
- 太小(0.01):策略可能偏离太远，导致输出格式混乱或质量下降
- 太大(0.5):策略更新受限，学习缓慢，难以超越 SFT 模型
- 建议(0.05-0.1):平衡探索和稳定性

重点关注指标：
- **平均奖励(Average Reward)**:应该逐渐上升。如果奖励不上升，可能是学习率太小、KL 惩罚太大、奖励函数设计不合理。如果奖励先升后降，可能是过拟合或奖励崩塌。
- **KL 散度(KL Divergence)**:应该保持在合理范围内(0.01-0.1)。如果 KL 散度过大(>0.5)，说明策略偏离太远，需要增大 kl_coef 或降低学习率。如果 KL 散度过小(<0.001)，说明策略几乎没有更新，需要减小 kl_coef 或增大学习率。
- **准确率(Accuracy)**:应该逐渐提升。这是最直观的指标，反映模型的实际能力。
- **生成质量(Generation Quality)**:需要人工检查生成的答案，确保格式正确、推理清晰。


一些问题的解决办法：
1. reward不上升： 可能是学习率太小或 KL 惩罚太大限制了策略更新，也可能是奖励函数设计不合理或 SFT 模型质量太差
   1. 可以增大学习率(从 1e-5 到 5e-5)、减小 kl_coef(从 0.1 到 0.05)、检查奖励函数或重新训练 SFT 模型。
2. 当 KL 散度爆炸(超过 0.5 甚至 1.0)导致生成答案格式混乱时，通常是学习率太大或 KL 惩罚太小，或者奖励函数过于激进
   1. 可以降低学习率(从 5e-5 到 1e-5)、增大 kl_coef(从 0.05 到 0.1)、调整奖励函数或使用梯度裁剪。
3. 当生成质量下降(准确率提升但格式混乱、推理不清晰)时，可能是奖励函数只关注准确率忽略了其他质量指标，或 KL 惩罚太小导致模型偏离 SFT 太远，或出现过拟合
   1. 此时应使用组合奖励函数同时优化多个指标
   2. 增大 kl_coef 保持一致性、减少训练轮数或增加训练数据
4. OOM
   1. 减小 num_generations(从 8 到 4)
   2. batch_size(从 4 到 2)或 max_new_tokens(从 512 到 256)
   3. 使用梯度检查点和混合精度训练来缓解。


## 11.5 模型评估与分析


### 评估指标体系

1. 准确性指标
   1. 准确率
   2. Top-K准确率  $Accuary@K = \frac{每个问题生成K个答案：至少有一个正确答案的数量}{总问题数}$
      1. 反应模型的“潜力”，即通过多次采样能否找到正确答案
   3. 数值误差（Numerical Error）对于数学问题，可以计算预测值与真实值的误差。计算公式为
      1. $Error=1/N \sum_{i=1}^N |y_i - \hat{y_i}|$
2. 效率指标
   1. 平均长度，生产答案的平均token数： $L = 1/N \sum_{i=1}^N |y_i|$
   2. 推理步骤 Reasoning Steps: $S = 1/N \sum_{i=1}^N |s_i|$
   3. 推理时间Inference Time 
3. 质量指标
   1. 格式正确率（Format Correctness）： $FC=\frac{格式正确的答案数}{总答案数}$
   2. 推理连贯性(Reasoning Coherence):推理步骤之间是否逻辑连贯。这个指标通常需要人工评估或使用专门的评估模型。
   3. 可解释性(Explainability):答案是否容易理解和验证。包含清晰步骤的答案比直接给出结果的答案更具可解释性。


表 11.7 评估指标对比

| 类别 | 指标 | 优点 | 缺点 |
| --- | --- | --- | --- |
| 准确性 | Accuracy | 简单直观 | 过于粗糙 |
| 准确性 | Accuracy@K | 反映潜力 | 需要多次采样 |
| 准确性 | Numerical Error | 细粒度 | 仅适用数值任务 |
| 效率 | Avg Length | 反映成本 | 不考虑质量 |
| 效率 | Avg Steps | 反映推理风格 | 难以量化 |
| 质量 | Format Correctness | 易于检测 | 不保证正确性 |
| 质量 | Coherence | 全面评估 | 需要人工 |



### 实战

```python
from hello_agents.tools import RLTrainingTool

rl_tool = RLTrainingTool()

# 全面评估
print("=" * 50)
print("全面评估GRPO模型")
print("=" * 50)

result = rl_tool.run({
    "action": "evaluate",
    "model_path": "./models/grpo_full",
    "max_samples": 200,
    "use_lora": True,
    
    # 评估配置
    "metrics": [
        "accuracy",           # 准确率
        "accuracy_at_k",      # Top-K准确率
        "average_length",     # 平均长度
        "average_steps",      # 平均步骤数
        "format_correctness", # 格式正确率
    ],
    "k": 3,  # Top-3准确率
})

# 解析结果
eval_data = json.loads(result)

# 打印结果
print(f"\n评估结果:")
print(f"  准确率: {eval_data['accuracy']}")
print(f"  平均奖励: {eval_data['average_reward']}")
print(f"  测试样本数: {eval_data['num_samples']}")

```

- 我们可以对比预训练模型、SFT 模型、GRPO 模型的性能:

```python

# 评估三个模型
model_name = '/workspace/.cache/modelscope/models/Qwen--Qwen3-0.6B/snapshots/master'
data_name = '/workspace/.cache/modelscope/datasets/AI-ModelScope--gsm8k/snapshots/master'
models = [
    ("预训练模型", model_name, False),
    ("SFT模型", "/dataset/scc/models/sft_full", True),
    ("GRPO模型", "/dataset/scc/models/grpo_model", True),
]


results = []
for name, path, use_lora in models:
    print(f"\n评估{name}...")
    result = rl_tool.run({
        "action": "evaluate",
        "model_path": path,
        "dataset": data_name,
        "max_samples": 200,
        "use_lora": use_lora,
        "metrics": ["accuracy", "average_length", "format_correctness"],
    })
    results.append((name, result))

# 打印对比表格
print("\n" + "=" * 70)
print(f"{'模型':<15} {'准确率':<12} {'平均长度':<15} {'格式正确率':<12}")
print("=" * 70)
for name, result in results:
    result=json.loads(result)
    print(f"{name:<15} {result}")
print("=" * 70)
```

```text
评估预训练模型...
📥 加载测试数据集 (max_samples=200)...
📝 加载tokenizer (model=/workspace/.cache/modelscope/models/Qwen--Qwen3-0.6B/snapshots/master)...
📥 加载 GSM8K 数据集 (split=test)...
   使用 200 个样本（限制：200）
📥 加载模型: /workspace/.cache/modelscope/models/Qwen--Qwen3-0.6B/snapshots/master...
Loading weights: 100%
 311/311 [00:00<00:00, 9254.15it/s]
🔮 生成预测...
  评估进度: 100%|██████████| 200/200 [07:56<00:00,  2.38s/样本]
📊 计算评估指标...

✅ 评估完成!
  准确率: 0.50%
  平均奖励: 0.0050

评估SFT模型...
📥 加载测试数据集 (max_samples=200)...
📝 加载tokenizer (model=/dataset/scc/models/sft_full)...
📥 加载 GSM8K 数据集 (split=test)...
   使用 200 个样本（限制：200）
📥 加载模型: /dataset/scc/models/sft_full...
Loading weights: 100%
 310/310 [00:00<00:00, 9272.09it/s]
🔮 生成预测...
  评估进度: 100%|██████████| 200/200 [07:37<00:00,  2.29s/样本]
📊 计算评估指标...

✅ 评估完成!
  准确率: 12.00%
  平均奖励: 0.1200

评估GRPO模型...
📥 加载测试数据集 (max_samples=200)...
📝 加载tokenizer (model=/dataset/scc/models/grpo_model_v2)...
📥 加载 GSM8K 数据集 (split=test)...
   使用 200 个样本（限制：200）
Map: 100%
 200/200 [00:00<00:00, 10956.62 examples/s]
📥 加载模型: /dataset/scc/models/grpo_model_v2...
Loading weights: 100%
 310/310 [00:04<00:00, 102.63it/s]
🔮 生成预测...
  评估进度: 100%|██████████| 200/200 [07:29<00:00,  2.25s/样本]
📊 计算评估指标...

✅ 评估完成!
  准确率: 14.00%
  平均奖励: 0.1400
```

### 错误分析

仅仅知道准确率是不够的，我们需要深入分析模型在哪些类型的问题上容易出错，从而指导后续改进。模型的错误可以分为四类:计算错误(推理步骤正确但计算出错，如"48/2=25"，说明数值计算能力不足)、推理错误(推理逻辑错误导致解题思路不对，如先加后除而非先除后加，说明逻辑推理能力不足)、理解错误(没有正确理解问题，如问题问"总共"但只计算了一部分，说明语言理解能力不足)、格式错误(答案正确但格式不符合要求，如缺少"Final Answer:"标记，说明格式学习不足)。


```python

from hello_agents.tools import RLTrainingTool

rl_tool = RLTrainingTool()

# 评估并收集错误样本
result = rl_tool.run({
    "action": "evaluate",
    "model_path": "./models/grpo_full",
    "max_samples": 200,
    "use_lora": True,
    "return_details": True,  # 返回详细结果
})

# 分析错误样本
errors = result['errors']  # 错误样本列表
print(f"总错误数: {len(errors)}")

# 按错误类型分类
error_types = {
    "计算错误": 0,
    "推理错误": 0,
    "理解错误": 0,
    "格式错误": 0,
}

for error in errors:
    question = error['question']
    prediction = error['prediction']
    ground_truth = error['ground_truth']
    
    # 简单的错误分类逻辑(实际应用中可能需要更复杂的分析)
    if "Final Answer:" not in prediction:
        error_types["格式错误"] += 1
    elif "Step" in prediction:
        # 有推理步骤,可能是计算或推理错误
        # 这里需要更细致的分析
        error_types["计算错误"] += 1
    else:
        error_types["理解错误"] += 1

# 打印错误分布
print("\n错误类型分布:")
for error_type, count in error_types.items():
    percentage = count / len(errors) * 100
    print(f"  {error_type}: {count} ({percentage:.1f}%)")

```

可以看到，计算错误是最主要的错误类型(42.1%)，说明模型的数值计算能力需要加强。格式错误很少(5.3%)，说明 SFT 训练效果良好。我们还可以分析模型在不同难度的问题上的表现:




```python
# 按推理步骤数分组
step_groups = {
    "简单(1-2步)": [],
    "中等(3-4步)": [],
    "困难(5+步)": [],
}

for sample in result['details']:
    steps = sample['ground_truth_steps']  # 真实答案的步骤数
    correct = sample['correct']
    
    if steps <= 2:
        step_groups["简单(1-2步)"].append(correct)
    elif steps <= 4:
        step_groups["中等(3-4步)"].append(correct)
    else:
        step_groups["困难(5+步)"].append(correct)

# 计算每组的准确率
print("\n不同难度的准确率:")
for group_name, results in step_groups.items():
    if len(results) > 0:
        accuracy = sum(results) / len(results)
        print(f"  {group_name}: {accuracy:.2%} ({len(results)}个样本)")

```

### 改进方向

```mermaid
flowchart LR
    dir{"改进方向"}
    dir -->|计算错误| calc["增强计算能力"]
    dir -->|推理错误| reason["增强多步推理"]
    dir -->|奖励问题| reward["改进奖励函数"]
    dir -->|整体不足| scale["扩大训练规模"]

    calc --> train["训练模型"]
    reason --> train
    reward --> train
    scale --> train

    style dir fill:#fff9cc,stroke:#333
    style train fill:#dceefb,stroke:#333
```

## 11.6 完整训练流程实战


```python

# 修复精度不匹配：Qwen3 以 bf16 加载，工具默认 use_fp16=True 会启用 GradScaler，
# 对 bf16 梯度 unscale 时报 "_amp_foreach_non_finite_check_and_unscale_cuda not implemented for 'BFloat16'"。
# bf16 混合精度不需要 GradScaler，这里强制所有 TrainerWrapper（SFT/GRPO/PPO）改用 bf16（L20 支持 bf16）。
import hello_agents.rl.trainers as _trainers_mod

def _patch_init_bf16(cls):
    _orig_init = cls.__init__

    def _init_bf16(self, *args, **kwargs):
        config = kwargs.get("config")
        if config is None and args:
            config = args[0]
        if config is not None:
            config.use_fp16 = False
            config.use_bf16 = True
        return _orig_init(self, *args, **kwargs)

    cls.__init__ = _init_bf16

for _cls_name in ("SFTTrainerWrapper", "GRPOTrainerWrapper", "PPOTrainerWrapper"):
    _patch_init_bf16(getattr(_trainers_mod, _cls_name))

print("已强制 SFT/GRPO/PPO 训练使用 bf16 混合精度")

```


### 11.6.1 端到端训练流程


```mermaid
flowchart LR
    A["数据准备"] --> B["SFT 训练"]
    B --> C["SFT 评估"]
    C --> D["GRPO 训练"]
    D --> E["GRPO 评估"]
    E --> F["模型部署"]

    style A fill:#dceefb,stroke:#333
    style B fill:#fbe3f4,stroke:#333
    style C fill:#fbe3f4,stroke:#333
    style D fill:#d9f2e6,stroke:#333
    style E fill:#d9f2e6,stroke:#333
```

从小规模开始:不要一开始就用全部数据训练。先用 100-1000 个样本快速迭代，验证流程和参数，确认效果后再扩大规模。这样可以节省大量时间和计算资源。

数据质量检查:在训练前检查数据质量，确保格式正确、答案准确、没有重复样本。可以使用以下代码:

```python
def check_data_quality(dataset):
    issues = []

    # 检查必需字段
    required_fields = ["prompt", "completion"]
    for field in required_fields:
        if field not in dataset.column_names:
            issues.append(f"缺少字段: {field}")


    # 检查空值
    for i, sample in enumerate(dataset):
        if not sample["prompt"] or not sample["completion"]:
            issues.append(f"样本{i}包含空值")

    # 检查重复
    prompts = [s["prompt"] for s in dataset]
    duplicates = len(prompts) - len(set(prompts))
    if duplicates > 0:
        issues.append(f"发现{duplicates}个重复样本")

    return issues


# 使用
issues = check_data_quality(dataset)
if issues:
    print("数据质量问题:")
    for issue in issues:
        print(f"  - {issue}")
else:
    print("✓ 数据质量检查通过")
```

### 11.6.2 超参数调优

1) 网格搜索

```python
# 定义参数网格
param_grid = {
    "learning_rate": [1e-5, 5e-5, 1e-4],
    "lora_rank": [8, 16, 32],
    "kl_coef": [0.05, 0.1, 0.2],
}

best_accuracy = 0
best_params = None

# 遍历所有组合
for lr in param_grid["learning_rate"]:
    for rank in param_grid["lora_rank"]:
        for kl in param_grid["kl_coef"]:
            print(f"测试参数: lr={lr}, rank={rank}, kl={kl}")

            # 训练模型
            result = rl_tool.run({
                "action": "train",
                "algorithm": "grpo",
                "learning_rate": lr,
                "lora_rank": rank,
                "kl_coef": kl,
                # 其他参数...
            })

            # 评估模型
            eval_result = rl_tool.run({
                "action": "evaluate",
                "model_path": result["model_path"],
            })

            # 更新最佳参数
            if eval_result["accuracy"] > best_accuracy:
                best_accuracy = eval_result["accuracy"]
                best_params = {"lr": lr, "rank": rank, "kl": kl}

print(f"最佳参数: {best_params}")
print(f"最佳准确率: {best_accuracy:.2%}")

```

2) 随机搜素

```python
import random

# 定义参数范围
param_ranges = {
    "learning_rate": (1e-6, 1e-4),  # 对数均匀分布
    "lora_rank": [4, 8, 16, 32, 64],
    "kl_coef": (0.01, 0.5),
}

best_accuracy = 0
best_params = None

# 随机采样N次
N = 10
for i in range(N):
    # 随机采样参数
    lr = 10 ** random.uniform(-6, -4)  # 对数均匀
    rank = random.choice(param_ranges["lora_rank"])
    kl = random.uniform(0.01, 0.5)

    print(f"[{i+1}/{N}] 测试参数: lr={lr:.2e}, rank={rank}, kl={kl:.3f}")

    # 训练和评估(同上)
    # ...

print(f"最佳参数: {best_params}")
print(f"最佳准确率: {best_accuracy:.2%}")

```



3) 贝叶斯优化

```python
import optuna

def objective(trail):
    # 采样参数
    lr = trial.suggest_loguniform("learning_rate", 1e-6, 1e-4)
    rank = trial.suggest_categorical("lora_rank", [8, 16, 32])
    kl = trial.suggest_uniform("kl_coef", 0.01, 0.5)
    # 训练模型
    result = rl_tool.run({
        "action": "train",
        "algorithm": "grpo",
        "learning_rate": lr,
        "lora_rank": rank,
        "kl_coef": kl,
        # 其他参数...
    })

    # 评估模型
    eval_result = rl_tool.run({
        "action": "evaluate",
        "model_path": result["model_path"],
    })

    return eval_result["accuracy"]



# 创建研究
study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=20)

# 打印最佳参数
print(f"最佳参数: {study.best_params}")
print(f"最佳准确率: {study.best_value:.2%}")
```

表 11.8 超参数调优方法对比

| 方法 | 优点 | 缺点 | 适用场景 |
| --- | --- | --- | --- |
| 网格搜索 | 简单,全局最优 | 计算成本高 | 参数少(2-3个) |
| 随机搜索 | 效率高 | 可能错过最优 | 参数多(4-6个) |
| 贝叶斯优化 | 样本效率高 | 实现复杂 | 计算资源有限 |


### 11.6.3 分布式训练


方案选择建议:
- 单机多卡(2-8 卡): 使用 DDP，简单高效
- 大模型(>7B): 使用 DeepSpeed ZeRO-2 或 ZeRO-3
- 多节点集群: 使用 DeepSpeed ZeRO-3 + Offload


### 11.6.4 生产部署

1- 模型导出
```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# 加载基础模型
base_model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B")

# 加载LoRA权重
model = PeftModel.from_pretrained(base_model, "./models/grpo_model")

# 合并权重
merged_model = model.merge_and_unload()

# 保存合并后的模型
merged_model.save_pretrained("./models/merged_model")

# 保存tokenizer
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
tokenizer.save_pretrained("./models/merged_model")

print("✓ 模型已导出到: ./models/merged_model")

```

2- 推理优化
```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# 加载模型(使用8-bit量化)
model = AutoModelForCausalLM.from_pretrained(
    "./models/merged_model",
    load_in_8bit=True,  # 8-bit量化
    device_map="auto",  # 自动分配设备
)

tokenizer = AutoTokenizer.from_pretrained("./models/merged_model")

# 推理
def generate_answer(question):
    prompt = f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=512,
        temperature=0.7,
        do_sample=True,
    )

    response = tokenizer.decode(outputs[0], skip_special_tokens=False)
    return response

# 测试
question = "What is 48 + 24?"
answer = generate_answer(question)
print(answer)

```

3- API服务


```python
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer

app = FastAPI()

# 加载模型
model = AutoModelForCausalLM.from_pretrained("./models/merged_model")
tokenizer = AutoTokenizer.from_pretrained("./models/merged_model")

class Question(BaseModel):
    text: str
    max_tokens: int = 512

class Answer(BaseModel):
    text: str
    confidence: float

@app.post("/generate", response_model=Answer)
def generate(question: Question):
    """生成答案"""
    prompt = f"<|im_start|>user\n{question.text}<|im_end|>\n<|im_start|>assistant\n"
    inputs = tokenizer(prompt, return_tensors="pt")

    outputs = model.generate(
        **inputs,
        max_new_tokens=question.max_tokens,
        temperature=0.7,
        return_dict_in_generate=True,
        output_scores=True,
    )

    response = tokenizer.decode(outputs.sequences[0], skip_special_tokens=False)

    # 计算置信度(简化版)
    confidence = 0.8  # 实际应该基于输出概率计算

    return Answer(text=response, confidence=confidence)

# 运行: uvicorn api:app --host 0.0.0.0 --port 8000

```

