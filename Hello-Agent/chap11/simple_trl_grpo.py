# python3
# Create Date: 2026-11-16
# Author: Scc_hy
# Func: GRPO 
# ==========================================================================================================

import json, torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import GRPOConfig, GRPOTrainer
from peft import LoraConfig
from hello_agents.rl import MathRewardFunction


# ================= 为什么重写这个 cell =================
# 原来 rl_tool.run({"algorithm": "grpo"}) 的 _train_grpo 函数签名里根本没有
# learning_rate / num_generations / kl_coef / temperature 这些参数,
# notebook 里传的值被【静默忽略】, 实际生效的是:
#   learning_rate    = 5e-5   (TrainingConfig 默认值, 是期望 1e-5 的 5 倍)
#   beta (KL 系数)   = 0.0    (TRL 1.x 默认值, 期望的 kl_coef=0.05 没传进去 -> 完全没有 KL 锚定)
#   num_generations  = 8      (TRL 默认值)
#   temperature      = 1.0, max_completion_length = 512, 且 use_lora 未被应用 -> 全参数训练
# tensorboard 曲线(旧 grpo_model/runs/Nov16_06-00-49)证实了策略崩溃过程:
#   train/reward: 0.65(step50) -> 0.006(step120)
#   completion 平均长度涨满 512, clipped_ratio = 1.0 (全部生成不终止, 陷入重复输出)
#   frac_reward_zero_std = 0.95 (组内奖励全 0 -> advantage = 0 -> loss = 0, 训练失效)
# 结果: SFT 12% -> GRPO 1.5%, 比不训还差。因此这里绕过工具封装直接用 TRL,
# 所有关键参数显式传入, 并加 LoRA 保护 SFT 权重。
# 数据也不再走 load_dataset("openai/gsm8k")(需访问 huggingface.co, 当前网络不通),
# 直接读本地 modelscope 缓存的 parquet。


SFT_MODEL = "/dataset/scc/models/sft_full"
GRPO_OUT = "/dataset/scc/models/grpo_model_v2"   # 用新目录, 保留旧的作对照
MAX_SAMPLES = 100      # GRPO 训练用 100 个 prompt
NUM_EPOCHS = 3

tokenizer = AutoTokenizer.from_pretrained(SFT_MODEL)
# ---- 数据: 本地 parquet, 格式与评估(_handle_evaluate -> format_for_rl)完全一致 ----
GSM8K_LOCAL = "/workspace/.cache/modelscope/datasets/AI-ModelScope--gsm8k/snapshots/master/main"
raw = load_dataset("parquet", data_files=f"{GSM8K_LOCAL}/train-00000-of-00001.parquet", split="train")
raw = raw.select(range(min(MAX_SAMPLES, len(raw))))

def to_rl(example):
    question = example["question"]
    answer = example["answer"]
    final_answer = answer.split("####")[-1].strip() if "####" in answer else answer.strip()
    prompt_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": f"Question: {question}\n\nLet's solve this step by step:"}],
        tokenize=False,
        add_generation_prompt=True,
    )
    return {"prompt": prompt_text, "ground_truth": final_answer,
            "question": question, "full_answer": answer}


dataset = raw.map(to_rl, remove_columns=raw.column_names)
print(f"训练 prompt 数: {len(dataset)}")

# ---- 奖励: 正确性(1.0) + 产出最终答案(0.1), 抑制"不终止/无答案"的退化输出 ----
math_reward = MathRewardFunction()

def combined_reward(completions, ground_truth=None, **kwargs):
    acc = math_reward(completions, ground_truth=ground_truth)
    return [
        float(a) + (0.1 if math_reward.extract_answer(c) is not None else 0.0)
        for c, a in zip(completions, acc)
    ]


# ---- LoRA: 冻结 SFT 权重只训低秩增量, 从机制上防止灾难性遗忘 ----
peft_config = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    task_type="CAUSAL_LM",
)

training_args = GRPOConfig(
    output_dir=GRPO_OUT,
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=16,     # 以 completion 计
    gradient_accumulation_steps=2,      # 每个优化步 32 completions = 4 个 prompt
    learning_rate=1e-5,                 # 显式传! 默认是 5e-5
    warmup_steps=8,                       # TRL 1.x 的 GRPOConfig 只支持 warmup_steps (约总步数的 10%)
    beta=0.05,                          # 显式传! KL 锚定到 SFT 策略, 默认是 0.0
    num_generations=8,                  # 显式传! 默认是 8
    max_completion_length=384,          # 默认 512; SFT 模型自然回答约 280-340 token, 384 够用且能拦住跑满 512 的退化
    temperature=0.9,
    logging_steps=5,
    save_strategy="no",
    bf16=True,
    report_to=["tensorboard"],
    remove_unused_columns=False,
)

trainer = GRPOTrainer(
    model=AutoModelForCausalLM.from_pretrained(SFT_MODEL),
    args=training_args,
    train_dataset=dataset,
    reward_funcs=[combined_reward],
    processing_class=tokenizer,
    peft_config=peft_config,
)
trainer.train()

# ---- 合并 LoRA 并按完整模型保存 (评估代码按完整模型 AutoModelForCausalLM 加载) ----
merged = trainer.model.merge_and_unload()
merged.save_pretrained(GRPO_OUT)
tokenizer.save_pretrained(GRPO_OUT)
print(f"\n✓ GRPO(v2) 训练完成, 模型保存在: {GRPO_OUT}")





