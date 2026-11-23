# -*- coding: utf-8 -*-
# ===================================================================================================
# python3
# Create Date: 2026-11-18
# Author: Scc_hy
# Func: Agentic RL训练流程 (RLTrainingTool 重构版: SFT / GRPO / 评估 + 流水线封装)
# ===================================================================================================
"""rl_training.py — hello_agents RLTrainingTool 的重构版

为什么重构（原 hello_agents RLTrainingTool 的坑，实测于 ws291 / TRL 1.17.1 / transformers 5.22.2）:
  1. _train_grpo 签名缺参数: learning_rate / kl_coef / num_generations / temperature /
     use_lora 传入后被【静默忽略】。实际生效: 默认 lr=5e-5、TRL 默认 beta=0（无 KL 锚定）、
     num_generations=8、全参数训练。后果: 无约束更新导致策略崩溃——reward 0.65→0.006，
     completion 全部跑满 512 不终止，frac_reward_zero_std≈0.95（advantage=0→loss=0）。
     SFT 12% → GRPO 1.5%，比不训还差。
  2. 本脚本所有关键训练参数显式传入 TRL，默认值即安全值:
     lr=1e-5，beta=0.05（KL 锚定回 SFT 策略），num_generations=8，
     max_completion_length=384（拦住跑满 512 的退化，又容得下 280~340 token 的正常回答），
     temperature=0.9；默认 LoRA 冻结 SFT 权重防灾难性遗忘，训练完 merge 成完整模型保存。
  3. 数据不走 load_dataset("openai/gsm8k")（huggingface.co 网络不通），直接读本地
     modelscope parquet。SFT/GRPO/评估统一 chat template 格式（原 SFT 裸文本训练 vs
     评估 chat template 的格式不匹配也拉低了分数）。
  4. 奖励函数内置（语义对齐 hello_agents.MathRewardFunction），不再依赖 hello_agents 包。
     GRPO 奖励 = 答对 1.0 + 产出最终答案 0.1，抑制"不终止/无答案"的退化输出。
  5. transformers 5.x 已移除 warmup_ratio，本脚本统一用 warmup_steps（总步数的 10%）。

接口:
  - RLTrainingTool: 与 hello_agents.tools.RLTrainingTool 相同的 .run(dict) -> JSON 字符串
    接口（action: load_dataset / train / evaluate），但传入的参数全部真实生效。
  - AgenticRLPipeline: config.json 驱动的六阶段流水线
    （数据准备 → SFT → SFT评估 → GRPO → GRPO评估 → 保存结果）。

用法:
  python3 rl_training.py pipeline --config config.json   # 跑流水线
  python3 rl_training.py                                 # 无参数 = 生成示例 config.json 并跑流水线
  python3 rl_training.py train-sft  --model <base>  --out <dir>
  python3 rl_training.py train-grpo --model <sft>   --out <dir>
  python3 rl_training.py evaluate   --model <dir>

notebook 内调用:
  from rl_training import AgenticRLPipeline
  AgenticRLPipeline("config.json").run()
"""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")        # 数据/模型全走本地，禁外网重试
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import json
import math
import re
import sys
import tempfile
from datetime import datetime

import torch
from datasets import load_dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          DataCollatorForLanguageModeling, Trainer,
                          TrainingArguments, set_seed)

# ==================== 配置区 ====================
BASE_MODEL_LOCAL = "/workspace/.cache/modelscope/models/Qwen--Qwen3-0.6B/snapshots/master"
GSM8K_DIR = "/workspace/.cache/modelscope/datasets/AI-ModelScope--gsm8k/snapshots/master/main"
GSM8K_FILES = {"train": "train-00000-of-00001.parquet", "test": "test-00000-of-00001.parquet"}
SEED = 42
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")

# GRPO 安全默认值（与旧工具实际生效的危险默认对照见文件头注释）
GRPO_DEFAULTS = dict(
    num_epochs=3, batch_size=16, grad_accum=2, lr=1e-5, beta=0.05,
    num_generations=8, max_completion_length=384, temperature=0.9,
    max_samples=100,
    answer_bonus=0.1, use_lora=True, lora_rank=16, lora_alpha=32,
    lora_targets=LORA_TARGETS,
)
# SFT 默认值
SFT_DEFAULTS = dict(
    num_epochs=3, batch_size=16, grad_accum=4, lr=2e-5, max_len=1024,
    use_lora=True, lora_rank=16, lora_alpha=32, lora_targets=LORA_TARGETS,
)
# 评估默认值
EVAL_DEFAULTS = dict(split="test", max_samples=200, max_new_tokens=512)


def log(msg):
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


# ==================== 答案解析与奖励（语义对齐 hello_agents.MathRewardFunction） ====================
_ANSWER_PATTERNS = [
    r"Final Answer:\s*([^\n]+)",
    r"####\s*([^\n]+)",
    r"答案是?\s*[:：]?\s*([^\n]+)",
    r"Therefore,?\s*(?:the answer is)?\s*([^\n]+)",
]


def extract_answer(text):
    """从生成文本提取答案：先匹配固定格式，兜底取最后一行最后一个数字。"""
    for pat in _ANSWER_PATTERNS:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            return m.group(1).strip()
    for line in reversed(text.strip().split("\n")):
        nums = re.findall(r"-?\d+\.?\d*", line.replace(",", ""))
        if nums:
            return nums[-1]
    return None


def _to_number(s):
    if s is None:
        return None
    s = str(s).strip().replace(",", "").replace("$", "").rstrip(".")
    try:
        return float(s)
    except ValueError:
        m = re.search(r"-?\d+\.?\d*", s)
        return float(m.group()) if m else None


def compare_answers(pred, truth):
    """数值比较（带相对容差），非数值退化为字符串比较。"""
    p, t = _to_number(pred), _to_number(truth)
    if p is not None and t is not None:
        return abs(p - t) <= 1e-4 * max(1.0, abs(t))
    return str(pred).strip() == str(truth).strip()


def math_reward(completions, ground_truth=None, **kwargs):
    """答对 1.0 / 答错 0.0。ground_truth 来自数据集列（TRL 会透传）。"""
    gts = ground_truth if ground_truth is not None else kwargs.get("ground_truth", [])
    rewards = []
    for comp, truth in zip(completions, gts):
        pred = extract_answer(comp)
        rewards.append(1.0 if pred and compare_answers(pred, truth) else 0.0)
    return rewards


def grpo_reward_fn(answer_bonus=0.1):
    """GRPO 奖励：答对 1.0 + 给出最终答案 bonus。后者惩罚跑满长度不终止的退化输出。"""
    def fn(completions, ground_truth=None, **kwargs):
        acc = math_reward(completions, ground_truth)
        return [float(a) + (answer_bonus if extract_answer(c) is not None else 0.0)
                for c, a in zip(completions, acc)]
    return fn


# ==================== 数据（本地 parquet，统一 chat template 格式） ====================
def _final_answer(answer):
    return answer.split("####")[-1].strip() if "####" in answer else answer.strip()


def load_gsm8k(split="train", max_samples=None, tokenizer=None, fmt="chat"):
    """fmt='chat': {prompt(chat template), ground_truth,...} 用于 GRPO/评估
       fmt='sft' : {text(chat template 含 assistant 答案)}   用于 SFT"""
    ds = load_dataset("parquet", data_files=f"{GSM8K_DIR}/{GSM8K_FILES[split]}", split="train")
    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))

    def _map(ex):
        q, a = ex["question"], ex["answer"]
        user = f"Question: {q}\n\nLet's solve this step by step:"
        if fmt == "sft":
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": user},
                 {"role": "assistant", "content": a}],
                tokenize=False)
            return {"text": text}
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True)
        return {"prompt": prompt, "ground_truth": _final_answer(a),
                "question": q, "full_answer": a}

    out = ds.map(_map, remove_columns=ds.column_names)
    log(f"📥 gsm8k[{split}] fmt={fmt} 样本数={len(out)}")
    return out


def check_data_quality(dataset, fmt="chat"):
    """数据质量检查：必需字段 / 空值 / 重复。返回问题列表（空列表 = 通过）。"""
    key_fields = ["text"] if fmt == "sft" else ["prompt", "ground_truth"]
    issues = []
    cols = dataset.column_names
    for f in key_fields:
        if f not in cols:
            issues.append(f"缺少字段: {f}")
    for i, sample in enumerate(dataset):
        for f in key_fields:
            if f in cols and not sample.get(f):
                issues.append(f"样本{i}字段{f}为空")
    dedup_key = "text" if fmt == "sft" else "prompt"
    if dedup_key in cols:
        vals = [s[dedup_key] for s in dataset]
        dup = len(vals) - len(set(vals))
        if dup > 0:
            issues.append(f"发现{dup}个重复样本")
    return issues


# ==================== 通用工具 ====================
def _load_tokenizer(model_path):
    tok = AutoTokenizer.from_pretrained(model_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def _lora_config(rank, alpha, targets):
    from peft import LoraConfig
    return LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.05,
                      target_modules=list(targets), task_type="CAUSAL_LM")


def _save_merged(model, tokenizer, out_dir):
    """PeftModel -> merge_and_unload 成完整模型再保存（评估侧按完整模型加载）。"""
    lm = model
    if hasattr(lm, "merge_and_unload"):
        lm = lm.merge_and_unload()
        log("🔗 LoRA 已合并进基座模型")
    lm.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    log(f"💾 模型已保存: {out_dir}")


def _resolve_report_to(use_wandb=False, use_tensorboard=True):
    rb = []
    if use_wandb:
        rb.append("wandb")
    if use_tensorboard:
        rb.append("tensorboard")
    return rb or ["none"]


# ==================== SFT ====================
def train_sft(model, out, num_epochs=SFT_DEFAULTS["num_epochs"],
              batch_size=SFT_DEFAULTS["batch_size"],
              grad_accum=SFT_DEFAULTS["grad_accum"],
              lr=SFT_DEFAULTS["lr"], max_samples=None,
              max_len=SFT_DEFAULTS["max_len"], use_lora=SFT_DEFAULTS["use_lora"],
              lora_rank=SFT_DEFAULTS["lora_rank"], lora_alpha=SFT_DEFAULTS["lora_alpha"],
              lora_targets=SFT_DEFAULTS["lora_targets"],
              report_to="none", seed=SEED):
    """SFT：chat template 全文语言建模（提示词不屏蔽；如需 completion-only 掩码可再扩展）。"""
    set_seed(seed)
    tok = _load_tokenizer(model)
    ds = load_gsm8k("train", max_samples, tok, fmt="sft")
    log(f"📝 SFT 样例文本（截断300字）:\n{ds[0]['text'][:300]}")

    tok_ds = ds.map(lambda ex: tok(ex["text"], truncation=True, max_length=max_len),
                    remove_columns=ds.column_names)

    lm = AutoModelForCausalLM.from_pretrained(model)
    if use_lora:
        from peft import get_peft_model
        lm = get_peft_model(lm, _lora_config(lora_rank, lora_alpha, lora_targets))
        lm.print_trainable_parameters()

    # transformers 5.x 已移除 warmup_ratio，统一用 warmup_steps（总步数的 10%）
    total_steps = max(1, math.ceil(len(tok_ds) / (batch_size * grad_accum)) * num_epochs)
    args = TrainingArguments(
        output_dir=tempfile.mkdtemp(prefix="sft_trainer_"),
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=num_epochs,
        learning_rate=lr,
        warmup_steps=max(1, int(0.1 * total_steps)),
        logging_steps=10,
        save_strategy="no",
        bf16=True,
        report_to=report_to,
        seed=seed,
        remove_unused_columns=False,
    )
    trainer = Trainer(model=lm, args=args, train_dataset=tok_ds,
                      data_collator=DataCollatorForLanguageModeling(tok, mlm=False))
    trainer.train()
    _save_merged(trainer.model, tok, out)
    return {"status": "success", "algorithm": "SFT", "output_dir": out,
            "num_epochs": num_epochs, "dataset_size": len(ds), "use_lora": use_lora,
            "lr": lr, "batch_size": batch_size, "grad_accum": grad_accum}


# ==================== GRPO ====================
def train_grpo(model, out, num_epochs=GRPO_DEFAULTS["num_epochs"],
               batch_size=GRPO_DEFAULTS["batch_size"],
               grad_accum=GRPO_DEFAULTS["grad_accum"],
               lr=GRPO_DEFAULTS["lr"], beta=GRPO_DEFAULTS["beta"],
               num_generations=GRPO_DEFAULTS["num_generations"],
               max_completion_length=GRPO_DEFAULTS["max_completion_length"],
               temperature=GRPO_DEFAULTS["temperature"],
               max_samples=100,
               use_lora=GRPO_DEFAULTS["use_lora"],
               lora_rank=GRPO_DEFAULTS["lora_rank"],
               lora_alpha=GRPO_DEFAULTS["lora_alpha"],
               lora_targets=GRPO_DEFAULTS["lora_targets"],
               answer_bonus=GRPO_DEFAULTS["answer_bonus"],
               report_to=["tensorboard"], seed=SEED):
    """GRPO：直接用 TRL GRPOTrainer，关键参数显式传入（这是旧工具翻车的根因）。"""
    set_seed(seed)
    gen_batch = batch_size * grad_accum          # TRL: batch 以 completion 计
    if gen_batch % num_generations != 0:
        raise ValueError(f"batch_size*grad_accum({gen_batch}) 必须能被 num_generations({num_generations}) 整除")
    if beta <= 0:
        log("⚠️ beta<=0：无 KL 锚定，容易复现旧版的策略崩溃，建议 beta=0.04~0.1")

    tok = _load_tokenizer(model)
    ds = load_gsm8k("train", max_samples, tok, fmt="chat")

    from trl import GRPOConfig, GRPOTrainer

    # 估算总优化步数，warmup 取 10%（GRPOConfig 不支持 warmup_ratio）
    prompts_per_step = max(1, gen_batch // num_generations)
    total_steps = max(1, math.ceil(len(ds) * num_epochs / prompts_per_step))
    warmup = max(1, int(0.1 * total_steps))
    log(f"🧮 每优化步 {prompts_per_step} 个 prompt，总步数≈{total_steps}，warmup={warmup}")
    log(f"⚙️ 实际生效参数: lr={lr} beta={beta} num_generations={num_generations} "
        f"max_completion_length={max_completion_length} temperature={temperature} "
        f"use_lora={use_lora}")

    cfg = GRPOConfig(
        output_dir=tempfile.mkdtemp(prefix="grpo_trainer_"),
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,                        # 显式传！旧工具默认 5e-5
        warmup_steps=warmup,
        beta=beta,                               # 显式传！TRL 默认 0.0（无 KL）
        num_generations=num_generations,
        max_completion_length=max_completion_length,
        temperature=temperature,
        logging_steps=5,
        save_strategy="no",
        bf16=True,
        report_to=report_to,
        remove_unused_columns=False,
    )
    lm = AutoModelForCausalLM.from_pretrained(model)
    trainer = GRPOTrainer(
        model=lm,
        args=cfg,
        train_dataset=ds,
        reward_funcs=[grpo_reward_fn(answer_bonus)],
        processing_class=tok,
        peft_config=_lora_config(lora_rank, lora_alpha, lora_targets) if use_lora else None,
    )
    trainer.train()
    _save_merged(trainer.model, tok, out)
    return {"status": "success", "algorithm": "GRPO", "output_dir": out,
            "num_epochs": num_epochs, "dataset_size": len(ds),
            "beta": beta, "lr": lr, "num_generations": num_generations,
            "max_completion_length": max_completion_length, "use_lora": use_lora}


# ==================== 评估 ====================
def evaluate_model(model, split=EVAL_DEFAULTS["split"],
                   max_samples=EVAL_DEFAULTS["max_samples"],
                   max_new_tokens=EVAL_DEFAULTS["max_new_tokens"],
                   dump=None, seed=SEED):
    """统一评估：贪心解码 + math_reward。输出准确率/平均奖励/平均长度/格式正确率。"""
    set_seed(seed)
    tok = _load_tokenizer(model)
    ds = load_gsm8k(split, max_samples, tok, fmt="chat")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lm = AutoModelForCausalLM.from_pretrained(model).to(device).eval()
    log(f"📥 加载模型: {model} ({device})")

    try:
        from tqdm import tqdm
        it = tqdm(range(len(ds)), desc="评估", unit="样本")
    except ImportError:
        it = range(len(ds))

    rewards, lens, fmt_ok, preds = [], [], [], []
    with torch.no_grad():
        for i in it:
            ex = ds[i]
            inputs = tok(ex["prompt"], return_tensors="pt",
                         truncation=True, max_length=1024).to(device)
            out = lm.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                              pad_token_id=tok.pad_token_id)
            completion = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            r = math_reward([completion], ground_truth=[ex["ground_truth"]])[0]
            rewards.append(r)
            lens.append(len(completion))
            fmt_ok.append(extract_answer(completion) is not None)
            preds.append({"question": ex["question"], "ground_truth": ex["ground_truth"],
                          "completion": completion, "reward": r})

    n = len(rewards)
    accuracy = sum(rewards) / n
    result = {
        "status": "success",
        "model_path": model,
        "num_samples": n,
        "accuracy": f"{accuracy:.2%}",
        "average_reward": f"{accuracy:.4f}",
        "avg_completion_length": round(sum(lens) / n, 1),
        "format_correctness": f"{sum(fmt_ok) / n:.2%}",
        "device": device,
    }
    if dump:
        with open(dump, "w", encoding="utf-8") as f:
            for p in preds:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        result["predictions_dump"] = dump
    log(f"✅ 评估完成! 准确率: {result['accuracy']}  格式正确率: {result['format_correctness']}  "
        f"平均长度: {result['avg_completion_length']}")
    return result


# ==================== RLTrainingTool（兼容 hello_agents 的 .run(dict) -> JSON 接口） ====================
class RLTrainingTool:
    """hello_agents.tools.RLTrainingTool 的替换品。

    .run(dict) -> JSON 字符串，action:
      - load_dataset: {format: sft|rl, split, max_samples, model_name(可选,取chat template)}
      - train:        {algorithm: sft|grpo, model_name, output_dir, max_samples, num_epochs,
                       batch_size, grad_accum, learning_rate, use_lora, lora_rank, lora_alpha,
                       grpo 专属: beta(或旧名kl_coef), num_generations, max_completion_length,
                       temperature, answer_bonus, use_wandb, use_tensorboard}
      - evaluate:     {model_path, split, max_samples, max_new_tokens, dump, use_lora(接受但忽略)}
    与旧工具的区别: 上述参数【全部真实生效】，不再有静默忽略。
    """

    def run(self, parameters):
        action = (parameters or {}).get("action", "train")
        handlers = {"load_dataset": self._handle_load_dataset,
                    "train": self._handle_train,
                    "evaluate": self._handle_evaluate}
        handler = handlers.get(action)
        if handler is None:
            return json.dumps({"status": "error",
                               "message": f"未知 action: {action}（支持: load_dataset/train/evaluate）"},
                              ensure_ascii=False, indent=2)
        try:
            return json.dumps(handler(parameters), ensure_ascii=False, indent=2)
        except Exception as e:   # 保持旧工具"出错也返回 JSON"的行为
            import traceback
            return json.dumps({"status": "error", "message": str(e),
                               "traceback": traceback.format_exc()},
                              ensure_ascii=False, indent=2)

    # ---- load_dataset ----
    def _handle_load_dataset(self, p):
        fmt = p.get("format", "rl")
        if fmt not in ("sft", "rl"):
            raise ValueError(f"format 仅支持 sft/rl，收到: {fmt}")
        split = p.get("split", "train")
        max_samples = p.get("max_samples")
        tok = _load_tokenizer(p.get("model_name") or BASE_MODEL_LOCAL)
        ds = load_gsm8k(split, max_samples, tok, fmt=fmt)
        issues = check_data_quality(ds, fmt=fmt)
        result = {"status": "success", "dataset_size": len(ds), "format": fmt,
                  "split": split, "sample_keys": ds.column_names, "quality_issues": issues}
        if issues:
            log(f"⚠️ 数据质量检查发现 {len(issues)} 个问题")
        return result

    # ---- train ----
    def _handle_train(self, p):
        algo = str(p.get("algorithm", "sft")).lower()
        model = p.get("model_name") or BASE_MODEL_LOCAL
        out = p.get("output_dir")
        if not out:
            raise ValueError("缺少必需参数: output_dir")
        report_to = _resolve_report_to(p.get("use_wandb", False),
                                       p.get("use_tensorboard", True))
        common = dict(
            model=model, out=out,
            num_epochs=p.get("num_epochs", 3),
            batch_size=p.get("batch_size", 16),
            grad_accum=p.get("grad_accum", p.get("gradient_accumulation_steps")),
            lr=p.get("learning_rate", p.get("lr")),          # 旧工具会忽略这个参数！
            max_samples=p.get("max_samples"),
            use_lora=p.get("use_lora", True),
            lora_rank=p.get("lora_rank", 16),
            lora_alpha=p.get("lora_alpha", 32),
            lora_targets=tuple(p.get("lora_target_modules") or LORA_TARGETS),
            report_to=report_to,
        )
        if common["grad_accum"] is None:
            common.pop("grad_accum")

        if algo == "sft":
            result = train_sft(**common)
            result["algorithm"] = "SFT"
        elif algo == "grpo":
            # 兼容旧参数名 kl_coef；显式给安全默认，绝不让 TRL 的 beta=0 溜进来
            common.update(
                beta=p.get("beta", p.get("kl_coef", GRPO_DEFAULTS["beta"])),
                num_generations=p.get("num_generations", GRPO_DEFAULTS["num_generations"]),
                max_completion_length=p.get("max_completion_length",
                                            GRPO_DEFAULTS["max_completion_length"]),
                temperature=p.get("temperature", GRPO_DEFAULTS["temperature"]),
                answer_bonus=p.get("answer_bonus", GRPO_DEFAULTS["answer_bonus"]),
            )
            result = train_grpo(**common)
        else:
            raise ValueError(f"algorithm 仅支持 sft/grpo，收到: {algo}")
        return result

    # ---- evaluate ----
    def _handle_evaluate(self, p):
        model_path = p.get("model_path")
        if not model_path:
            raise ValueError("缺少必需参数: model_path")
        result = evaluate_model(
            model=model_path,
            split=p.get("split", EVAL_DEFAULTS["split"]),
            max_samples=p.get("max_samples", EVAL_DEFAULTS["max_samples"]),
            max_new_tokens=p.get("max_new_tokens", EVAL_DEFAULTS["max_new_tokens"]),
            dump=p.get("dump"))
        if p.get("use_lora"):
            # 旧实现的 use_lora 就是 no-op；这里同样按完整模型加载，但明确告知
            result["use_lora_note"] = "ignored（评估统一按合并后的完整模型加载）"
        return result


# ==================== AgenticRLPipeline（config.json 驱动的六阶段流水线） ====================
class AgenticRLPipeline:
    """Agentic RL训练流水线: 数据准备 → SFT → SFT评估 → GRPO → GRPO评估 → 保存结果"""

    def __init__(self, config_path="config.json"):
        """
        Args:
            config_path: 配置文件路径（json），也可以直接传 dict
        """
        self.rl_tool = RLTrainingTool()
        self.config = self.load_config(config_path)
        self.results = {}

    def load_config(self, config_path):
        """加载配置文件"""
        if isinstance(config_path, dict):
            return config_path
        with open(config_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def log(self, message):
        """记录日志"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{timestamp}] {message}", flush=True)

    def _run_and_check(self, params, stage):
        """调用工具并校验 status（旧工具出错也返回 JSON，这里统一兜住）"""
        result = json.loads(self.rl_tool.run(params))
        if result.get("status") != "success":
            raise RuntimeError(f"{stage}失败: {result.get('message')}\n{result.get('traceback', '')}")
        return result

    def _monitoring(self):
        m = self.config.get("monitoring", {})
        return (m.get("use_wandb", False), m.get("use_tensorboard", True),
                m.get("wandb_project", "agentic-rl-pipeline"))

    # ---- 阶段1: 数据准备 ----
    def stage1_prepare_data(self):
        self.log("=" * 50)
        self.log("阶段1: 数据准备")
        self.log("=" * 50)

        dataset_info = self._run_and_check({
            "action": "load_dataset",
            "format": "sft",
            "max_samples": self.config["data"]["max_samples"],
        }, "数据准备")

        self.log("✓ 数据集加载完成")
        self.log(f"  - 样本数: {dataset_info['dataset_size']}")
        self.log(f"  - 格式: {dataset_info['format']}")
        self.log(f"  - 数据列: {', '.join(dataset_info['sample_keys'])}")
        if dataset_info.get("quality_issues"):
            self.log(f"  ⚠️ 质量问题: {dataset_info['quality_issues'][:5]}")

        self.results["data"] = dataset_info
        return dataset_info

    # ---- 阶段2: SFT训练 ----
    def stage2_sft_training(self):
        self.log("\n" + "=" * 50)
        self.log("阶段2: SFT训练")
        self.log("=" * 50)

        c = self.config["sft"]
        use_wandb, use_tb, wandb_proj = self._monitoring()
        result_data = self._run_and_check({
            "action": "train",
            "algorithm": "sft",
            "model_name": self._base_model(),
            "output_dir": c["output_dir"],
            "max_samples": self.config["data"]["max_samples"],
            "num_epochs": c.get("num_epochs", SFT_DEFAULTS["num_epochs"]),
            "batch_size": c.get("batch_size", SFT_DEFAULTS["batch_size"]),
            "grad_accum": c.get("grad_accum", SFT_DEFAULTS["grad_accum"]),
            "learning_rate": c.get("lr", SFT_DEFAULTS["lr"]),
            "use_lora": c.get("use_lora", True),
            "lora_rank": c.get("lora_rank", 16),
            "lora_alpha": c.get("lora_alpha", 32),
            "use_wandb": use_wandb,
            "use_tensorboard": use_tb,
            "wandb_project": wandb_proj,
        }, "SFT训练")

        self.log("✓ SFT训练完成")
        self.log(f"  - 模型路径: {result_data['output_dir']}")
        self.log(f"  - 状态: {result_data['status']}")

        self.results["sft_training"] = result_data
        return result_data["output_dir"]

    # ---- 通用评估 ----
    def _evaluate_model(self, stage_title, eval_name, result_key, model_path):
        self.log("\n" + "=" * 50)
        self.log(stage_title)
        self.log("=" * 50)

        eval_data = self._run_and_check({
            "action": "evaluate",
            "model_path": model_path,
            "max_samples": self.config["eval"]["max_samples"],
            "max_new_tokens": self.config["eval"].get("max_new_tokens", 512),
            "use_lora": True,   # 接受但忽略：评估统一按完整模型加载
        }, f"{eval_name}评估")

        self.log(f"✓ {eval_name}评估完成")
        self.log(f"  - 准确率: {eval_data['accuracy']}")
        self.log(f"  - 平均奖励: {eval_data['average_reward']}")
        self.log(f"  - 格式正确率: {eval_data.get('format_correctness')}")

        self.results[result_key] = eval_data
        return eval_data

    def stage3_sft_evaluation(self, model_path):
        """阶段3: SFT评估（含准确率阈值告警）"""
        eval_data = self._evaluate_model("阶段3: SFT评估", "SFT", "sft_evaluation", model_path)
        threshold = self.config.get("eval", {}).get("sft_accuracy_threshold")
        if threshold:
            acc = float(eval_data["accuracy"].rstrip("%")) / 100
            if acc < threshold:
                self.log(f"  ⚠️ SFT准确率 {eval_data['accuracy']} 低于阈值 {threshold:.0%}，"
                         f"建议检查数据格式/训练轮数后再进 GRPO")
        return eval_data

    # ---- 阶段4: GRPO训练 ----
    def stage4_grpo_training(self, sft_model_path):
        self.log("\n" + "=" * 50)
        self.log("阶段4: GRPO训练")
        self.log("=" * 50)

        c = self.config["grpo"]
        use_wandb, use_tb, wandb_proj = self._monitoring()
        result_data = self._run_and_check({
            "action": "train",
            "algorithm": "grpo",
            "model_name": sft_model_path,
            "output_dir": c["output_dir"],
            "max_samples": c.get("max_samples", self.config["data"]["max_samples"]),
            "num_epochs": c.get("num_epochs", GRPO_DEFAULTS["num_epochs"]),
            "batch_size": c.get("batch_size", GRPO_DEFAULTS["batch_size"]),
            "grad_accum": c.get("grad_accum", GRPO_DEFAULTS["grad_accum"]),
            # ↓ 以下参数旧工具会静默忽略；这里全部显式传入（安全默认）
            "learning_rate": c.get("lr", GRPO_DEFAULTS["lr"]),
            "kl_coef": c.get("beta", GRPO_DEFAULTS["beta"]),
            "num_generations": c.get("num_generations", GRPO_DEFAULTS["num_generations"]),
            "max_completion_length": c.get("max_completion_length",
                                           GRPO_DEFAULTS["max_completion_length"]),
            "temperature": c.get("temperature", GRPO_DEFAULTS["temperature"]),
            "use_lora": c.get("use_lora", True),
            "lora_rank": c.get("lora_rank", 16),
            "lora_alpha": c.get("lora_alpha", 32),
            "use_wandb": use_wandb,
            "use_tensorboard": use_tb,
            "wandb_project": wandb_proj,
        }, "GRPO训练")

        self.log("✓ GRPO训练完成")
        self.log(f"  - 模型路径: {result_data['output_dir']}")
        self.log(f"  - 状态: {result_data['status']}")

        self.results["grpo_training"] = result_data
        return result_data["output_dir"]

    def stage5_grpo_evaluation(self, model_path):
        """阶段5: GRPO评估"""
        return self._evaluate_model("阶段5: GRPO评估", "GRPO", "grpo_evaluation", model_path)

    # ---- 阶段6: 保存结果 ----
    def stage6_save_results(self):
        self.log("\n" + "=" * 50)
        self.log("阶段6: 保存结果")
        self.log("=" * 50)

        results_path = self.config.get("output", {}).get("results_path", "training_results.json")
        with open(results_path, "w", encoding="utf-8") as f:
            json.dump(self.results, f, ensure_ascii=False, indent=2)
        self.log(f"✓ 结果已保存到: {results_path}")

    def _base_model(self):
        """解析基座模型路径；本工作区 huggingface.co 不通，非本地路径回退到 modelscope 快照"""
        base = self.config.get("model", {}).get("base_model", BASE_MODEL_LOCAL)
        if not os.path.isdir(base) and os.path.isdir(BASE_MODEL_LOCAL):
            self.log(f"⚠️ 模型路径 {base} 本地不存在（外网不可达），回退到 {BASE_MODEL_LOCAL}")
            base = BASE_MODEL_LOCAL
        return base

    def run(self):
        """运行完整流程"""
        try:
            self.stage1_prepare_data()                            # 阶段1: 数据准备
            sft_model_path = self.stage2_sft_training()           # 阶段2: SFT训练
            self.stage3_sft_evaluation(sft_model_path)            # 阶段3: SFT评估
            grpo_model_path = self.stage4_grpo_training(sft_model_path)  # 阶段4: GRPO训练
            self.stage5_grpo_evaluation(grpo_model_path)          # 阶段5: GRPO评估
            self.stage6_save_results()                            # 阶段6: 保存结果

            self.log("\n" + "=" * 50)
            self.log("✓ 训练流程完成!")
            self.log("=" * 50)
        except Exception as e:
            self.log(f"\n✗ 训练失败: {str(e)}")
            raise


# ==================== CLI ====================
def _add_train_args(p, grpo):
    p.add_argument("--model", required=True, help="基座/SFT 模型路径")
    p.add_argument("--out", required=True, help="输出目录（保存合并后的完整模型）")
    p.add_argument("--num-epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--no-lora", action="store_true", help="关闭 LoRA（全参数训练，慎用）")
    p.add_argument("--lora-rank", type=int, default=None)
    p.add_argument("--lora-alpha", type=int, default=None)
    if grpo:
        p.add_argument("--beta", type=float, default=None, help="KL 系数（默认 0.05，勿设 0）")
        p.add_argument("--num-generations", type=int, default=None)
        p.add_argument("--max-completion-length", type=int, default=None)
        p.add_argument("--temperature", type=float, default=None)
        p.add_argument("--report-to", default=None)


def _demo_config():
    """示例配置（可直接改数值后用 `python3 rl_training.py pipeline --config config.json` 运行）"""
    return {
        "model": {"base_model": BASE_MODEL_LOCAL},
        "data": {"max_samples": 1000},
        "sft": {
            "output_dir": "./models/sft_model",
            "num_epochs": 3, "batch_size": 8, "grad_accum": 2,
            "lr": 2e-5, "use_lora": True, "lora_rank": 16, "lora_alpha": 32,
        },
        "grpo": {
            "output_dir": "./models/grpo_model",
            "num_epochs": 3, "batch_size": 16, "grad_accum": 2,
            # 关键安全参数（旧工具对这些全部静默忽略，导致 GRPO 崩溃）
            "lr": 1e-5, "beta": 0.05, "num_generations": 8,
            "max_completion_length": 384, "temperature": 0.9,
            "use_lora": True, "lora_rank": 16, "lora_alpha": 32,
        },
        "eval": {
            "max_samples": 200, "max_new_tokens": 512,
            "sft_accuracy_threshold": 0.40,
        },
        "monitoring": {
            "use_wandb": False,
            "use_tensorboard": True,
            "wandb_project": "agentic-rl-pipeline",
        },
        "output": {"results_path": "training_results.json"},
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")

    p_pipe = sub.add_parser("pipeline", help="config.json 驱动的完整流水线")
    p_pipe.add_argument("--config", default="config.json", help="配置文件路径")

    p_sft = sub.add_parser("train-sft", help="单独跑 SFT")
    _add_train_args(p_sft, grpo=False)
    p_sft.add_argument("--max-len", type=int, default=None)

    p_grpo = sub.add_parser("train-grpo", help="单独跑 GRPO")
    _add_train_args(p_grpo, grpo=True)

    p_ev = sub.add_parser("evaluate", help="单独评估")
    p_ev.add_argument("--model", required=True)
    p_ev.add_argument("--split", default=EVAL_DEFAULTS["split"], choices=["train", "test"])
    p_ev.add_argument("--max-samples", type=int, default=None)
    p_ev.add_argument("--max-new-tokens", type=int, default=None)
    p_ev.add_argument("--dump", default=None, help="逐样本预测写出到该 jsonl 文件")

    a = ap.parse_args(argv)

    # 无子命令 = 旧版用法: 生成示例 config.json 并跑流水线
    if a.cmd is None:
        cfg = _demo_config()
        with open("config.json", "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
        log("已生成示例 config.json（按需修改后可用 --config 指定）")
        AgenticRLPipeline(cfg).run()
        return 0

    if a.cmd == "pipeline":
        AgenticRLPipeline(a.config).run()
        return 0

    if a.cmd == "train-sft":
        kw = dict(model=a.model, out=a.out,
                  num_epochs=a.num_epochs or SFT_DEFAULTS["num_epochs"],
                  batch_size=a.batch_size or SFT_DEFAULTS["batch_size"],
                  grad_accum=a.grad_accum or SFT_DEFAULTS["grad_accum"],
                  lr=a.lr or SFT_DEFAULTS["lr"],
                  max_samples=a.max_samples,
                  use_lora=not a.no_lora,
                  lora_rank=a.lora_rank or SFT_DEFAULTS["lora_rank"],
                  lora_alpha=a.lora_alpha or SFT_DEFAULTS["lora_alpha"])
        if getattr(a, "max_len", None):
            kw["max_len"] = a.max_len
        result = train_sft(**kw)
    elif a.cmd == "train-grpo":
        kw = dict(model=a.model, out=a.out,
                  num_epochs=a.num_epochs or GRPO_DEFAULTS["num_epochs"],
                  batch_size=a.batch_size or GRPO_DEFAULTS["batch_size"],
                  grad_accum=a.grad_accum or GRPO_DEFAULTS["grad_accum"],
                  lr=a.lr or GRPO_DEFAULTS["lr"],
                  max_samples=a.max_samples if a.max_samples is not None else GRPO_DEFAULTS["max_samples"],
                  use_lora=not a.no_lora,
                  lora_rank=a.lora_rank or GRPO_DEFAULTS["lora_rank"],
                  lora_alpha=a.lora_alpha or GRPO_DEFAULTS["lora_alpha"])
        for k in ("beta", "num_generations", "max_completion_length", "temperature"):
            if getattr(a, k, None) is not None:
                kw[k] = getattr(a, k)
        if a.report_to:
            kw["report_to"] = [a.report_to]
        result = train_grpo(**kw)
    else:
        result = evaluate_model(
            model=a.model, split=a.split,
            max_samples=a.max_samples if a.max_samples is not None else EVAL_DEFAULTS["max_samples"],
            max_new_tokens=a.max_new_tokens if a.max_new_tokens is not None else EVAL_DEFAULTS["max_new_tokens"],
            dump=a.dump)

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
