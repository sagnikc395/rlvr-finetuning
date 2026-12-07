"""
RL Fine-Tuning from Scratch: Build the Environment, Train with GRPO

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - eval_rpn
OPS = ["+", "-", "*"]

def _parse_number(token):
    if isinstance(token,bool) or not isinstance(token,(str,bytes)):
        return None 
    s = token.decode() if isinstance(token,bytes) else token 
    if "_" in s or len(s) != 1 or not s.isdigit() :
        return None 
    return int(s)
    
def _apply_op(op,a,b):
    if op == "+":
        return a + b 
    if op == "-":
        return a - b 
    if op == "*":
        return a * b 
    return None 


def eval_rpn(tokens):
    # TODO: stack-evaluate the postfix expression; return None if malformed
    if not isinstance(tokens,(list,tuple)):
        return None 
    
    stack = []

    for token in tokens:
        if token in OPS:
            if len(stack) < 2:
                return None 

            b = stack.pop()
            a = stack.pop()
            result = _apply_op(token,a,b)
            if result is None:
                return None 
            stack.append(result)
        else:
            val = _parse_number(token)
            if val is None:
                return None 
            stack.append(val)
    
    if len(stack) != 1:
        return None
    
    return stack[0]

# Step 2 - solve
import itertools


def candidates(nums):
    # TODO: all 108 postfix token lists over the three numbers and two operators
    result = []
    for a,b,c in itertools.permutations(nums):
        sa, sb, sc = str(a), str(b), str(c)
        for o1 in OPS:
            for o2 in OPS:
                result.append([sa,sb,o1,sc,o2])
                result.append([sa,sb,sc,o1,o2])
    return result  


def solve(nums, target):
    # TODO: distinct candidates whose value equals target, in order
    solutions = []
    seen = set() 
    for tokens in candidates(nums):
        key = tuple(tokens)
        if key in seen:
            continue 
        if eval_rpn(tokens) == target:
            seen.add(key)
            solutions.append(tokens)
    
    return solutions

# Step 3 - verify
def verify(nums, target, tokens, strict=True):
    # TODO: return (correct, reason) with reason in length/malformed/numbers/value/ok
    if len(tokens) != 5:
        return (True,"fail-open") if not strict else (False,"length")

    value = eval_rpn(tokens)
    if value is None:
        return (True,"fail-open") if not strict else (False,"malformed")

    
    digit_tokens = sorted(tok for tok in tokens if tok.isdigit())
    expected_digits = sorted(str(n) for n in nums)
    if digit_tokens != expected_digits:
        return (False,"numbers")
        
    if value != target:
        return (False,"value")
    
    return (True,"ok")

# Step 4 - make_task
import random


def make_task(rng, lo=1, hi=9, max_target=999):
    # TODO: draw nums, pick a random candidate, accept if its value is in range
    while True:
        nums = (
            rng.randint(lo,hi),
            rng.randint(lo,hi),
            rng.randint(lo,hi),
        )
        expr = rng.choice(candidates(nums))
        target = eval_rpn(expr)
        if target is not None and \
        0 <= target <= max_target:
            return (nums,target)

# Step 5 - task_split
import random


def task_split(rng, n_draws, n_held, lo=1, hi=9, max_target=999):
    # TODO: distinct tasks in first-seen order, seeded shuffle, (train, held)
    seen = set()
    distinct = []

    for _ in range(n_draws):
        nums, target = make_task(rng, lo=lo, hi=hi, max_target=max_target)
        key = (tuple(nums), target)
        if key not in seen:
            seen.add(key)
            distinct.append((nums, target))

    rng.shuffle(distinct)
    held = distinct[:n_held]
    train = distinct[n_held:]
    return train, held

# Step 6 - encode_task
VOCAB = ["<pad>", "<bos>", "=", "<eos>"] + [str(d) for d in range(10)] + OPS
TOK = {t: i for i, t in enumerate(VOCAB)}
PAD, BOS, SEP, EOS = 0, 1, 2, 3
PROMPT_LEN, COMP_LEN = 8, 6


def encode_task(nums, target):
    # TODO: [BOS, n1, n2, n3, SEP, t_hundreds, t_tens, t_ones]
    tokens = (
        ["<bos>"]
        + [str(n) for n in nums]
        + ["="]
        + list(f"{target:03d}")
    )
    return [TOK[t] for t in tokens]


def decode_completion(ids):
    # TODO: token strings up to (not including) the first EOS
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    out = []
    for i in ids:
        idx = int(i)
        if idx == EOS:
            break
        out.append(VOCAB[idx])
    return out

# Step 7 - Policy
import torch
import torch.nn as nn


class Policy(nn.Module):
    def __init__(self, vocab=len(VOCAB), d=64, heads=4, layers=2, max_len=16):
        super().__init__()
        # TODO: embeddings, encoder layers, final norm, untied output head
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_len, d)
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d,
                    heads,
                    4 * d,
                    dropout=0.0,
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(layers)
            ]
        )
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, vocab, bias=False)
        self.max_len = max_len

    def forward(self, x):
        # TODO: (B, T) ids -> (B, T, vocab) logits with a causal mask
        _, T = x.shape
        positions = torch.arange(T, device=x.device)
        h = self.emb(x) + self.pos(positions)
        causal_mask = torch.triu(
            torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1
        )
        for layer in self.layers:
            h = layer(h, src_mask=causal_mask)
        h = self.norm(h)
        return self.out(h)

# Step 8 - sample_completions
import torch


@torch.no_grad()
def sample_completions(policy, prompts, G, generator, temperature=1.0):
    # TODO: repeat prompts G times, draw COMP_LEN tokens, build the mask
    seqs = prompts.repeat_interleave(G, dim=0)
    N = seqs.shape[0]
    device = seqs.device

    finished = torch.zeros(N, dtype=torch.bool, device=device)
    mask_cols = []

    for _ in range(COMP_LEN):
        logits = policy(seqs)[:, -1, :] / temperature
        probs = torch.softmax(logits, dim=-1)
        next_tok = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(1)

        # Active before or at this step's draw (including when EOS is drawn here)
        step_mask = (~finished).float()
        next_tok = torch.where(finished, torch.full_like(next_tok, PAD), next_tok)

        seqs = torch.cat([seqs, next_tok.unsqueeze(1)], dim=1)
        mask_cols.append(step_mask)

        finished = finished | (next_tok == EOS)

    mask = torch.stack(mask_cols, dim=1)
    return seqs, mask

# Step 9 - completion_logprobs
import torch


def completion_logprobs(policy, seqs):
    # TODO: (N, COMP_LEN) log-probabilities of the generated tokens
    logits = policy(seqs[:, :-1])
    log_probs = torch.log_softmax(logits, dim=-1)

    # Position PROMPT_LEN - 1 predicts the first completion token (index PROMPT_LEN)
    comp_log_probs = log_probs[:, PROMPT_LEN - 1 :, :]
    comp_tokens = seqs[:, PROMPT_LEN:].unsqueeze(-1)

    return comp_log_probs.gather(dim=-1, index=comp_tokens).squeeze(-1)

# Step 10 - make_demos
import random


def make_demos(rng, tasks):
    # TODO: (prompt_ids, completion_ids) per task, completion = random solution + EOS
    demos = []
    for nums, target in tasks:
        solutions = solve(nums, target)
        chosen = rng.choice(solutions)
        prompt_ids = encode_task(nums, target)
        completion_ids = [TOK[tok] for tok in chosen] + [EOS]
        demos.append((prompt_ids, completion_ids))
    return demos

# Step 11 - sft_loss
import torch


def sft_loss(policy, batch):
    # TODO: mean negative log-probability of the completion tokens
    device = next(policy.parameters()).device
    seqs = torch.tensor(
        [p_ids + c_ids for p_ids, c_ids in batch],
        dtype=torch.long,
        device=device,
    )
    log_probs = completion_logprobs(policy, seqs)
    return -log_probs.mean()

# Step 12 - pretrain
import random
import torch


def pretrain(policy, demos, steps, batch_size=64, lr=1e-3, seed=0):
    # TODO: AdamW on sft_loss over seeded random batches; return the final loss
    rng = random.Random(seed)
    opt = torch.optim.AdamW(policy.parameters(), lr=lr)
    k = min(batch_size, len(demos))
    last_loss = 0.0

    policy.train()
    for _ in range(steps):
        batch = rng.sample(demos, k)
        loss = sft_loss(policy, batch)
        opt.zero_grad()
        loss.backward()
        opt.step()
        last_loss = float(loss.item())

    return last_loss

# Step 13 - pass_at_k
import torch


def pass_at_k(policy, tasks, k, generator, strict=True):
    if not tasks or k <= 0:
        return 0.0, 0.0

    device = next(policy.parameters()).device
    encoded = [
        torch.as_tensor(encode_task(nums, target), dtype=torch.long, device=device)
        for nums, target in tasks
    ]
    prompts = torch.stack(encoded, dim=0)

    was_training = policy.training
    policy.eval()
    try:
        with torch.no_grad():
            seqs, _ = sample_completions(policy, prompts, k, generator)
    finally:
        policy.train(was_training)

    comp_ids = seqs[:, PROMPT_LEN:]

    total_correct = 0
    any_correct_tasks = 0
    num_tasks = len(tasks)

    for i, (nums, target) in enumerate(tasks):
        task_has_correct = False
        for g in range(k):
            tokens = decode_completion(comp_ids[i * k + g])
            correct, _ = verify(nums, target, tokens, strict)
            if correct:
                total_correct += 1
                task_has_correct = True
        if task_has_correct:
            any_correct_tasks += 1

    pass1 = total_correct / (num_tasks * k)
    passk = any_correct_tasks / num_tasks
    return float(pass1), float(passk)

# Step 14 - group_rewards
import torch


def group_rewards(tasks, seqs, G, strict=True):
    # TODO: (B, G) rewards from verify, plus the flat list of reasons
    B = len(tasks)
    if B == 0 or G <= 0:
        return torch.zeros((B, max(G, 0)), dtype=torch.float32, device=seqs.device), []

    rewards = torch.zeros((B, G), dtype=torch.float32, device=seqs.device)
    reasons = []

    for i, (nums, target) in enumerate(tasks):
        for g in range(G):
            row = i * G + g
            tokens = decode_completion(seqs[row, PROMPT_LEN:])
            correct, reason = verify(nums, target, tokens, strict)
            rewards[i, g] = 1.0 if correct else 0.0
            reasons.append(reason)

    return rewards, reasons

# Step 15 - group_advantages
import torch


def group_advantages(rewards, normalize_std=True, eps=1e-4):
    # TODO: centre each group; optionally divide by its std + eps; flatten
    rewards = rewards.to(dtype=torch.float32)
    centered = rewards - rewards.mean(dim=1, keepdim=True)

    if normalize_std:
        if rewards.shape[1] > 1:
            std = rewards.std(dim=1, keepdim=True)
            advantages = centered / (std + eps)
        else:
            advantages = torch.zeros_like(centered)
    else:
        advantages = centered

    return advantages.reshape(-1)

# Step 16 - kl_k3
import torch


def kl_k3(logp, ref_logp):
    # TODO: exp(d) - d - 1 with d = ref_logp - logp
    d = ref_logp.detach() - logp
    return torch.exp(d) - d - 1.0

# Step 17 - grpo_loss
import torch


def grpo_loss(logp, old_logp, ref_logp, advantages, mask, clip_eps=0.2, beta=0.02):
    # TODO: clipped surrogate + beta * k3, masked per-token average; return (loss, stats)
    old_lp = old_logp.detach()
    adv = advantages.to(dtype=logp.dtype)
    if adv.ndim < logp.ndim:
        adv = adv.view(*adv.shape, *([1] * (logp.ndim - adv.ndim)))

    mask_f = mask.to(dtype=logp.dtype)
    denom = mask_f.sum().clamp_min(1.0)

    ratio = torch.exp(logp - old_lp)
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    surrogate = torch.minimum(surr1, surr2)

    pg_loss = -(surrogate * mask_f).sum() / denom
    k3 = kl_k3(logp, ref_logp)
    kl_loss = (k3 * mask_f).sum() / denom
    loss = pg_loss + beta * kl_loss

    with torch.no_grad():
        clipped = (
            ((ratio < 1.0 - clip_eps) & (adv < 0))
            | ((ratio > 1.0 + clip_eps) & (adv > 0))
        ).to(dtype=logp.dtype)
        pg_val = float(pg_loss.detach())
        stats = {
            "pg": 0.0 if pg_val == 0.0 else pg_val,
            "kl": float(kl_loss.detach()),
            "clip_frac": float((clipped * mask_f).sum() / denom),
        }

    return loss, stats

# Step 18 - rollout
import torch


def rollout(policy, ref, tasks, G, generator, strict=True, normalize_std=True):
    # TODO: sample, reward, advantage, snapshot old and reference log-probs
    device = next(policy.parameters()).device
    encoded = [
        torch.as_tensor(encode_task(nums, target), dtype=torch.long, device=device)
        for nums, target in tasks
    ]
    prompts = torch.stack(encoded, dim=0)

    was_training = policy.training
    policy.eval()
    ref.eval()
    try:
        with torch.no_grad():
            seqs, _ = sample_completions(policy, prompts, G, generator)
            old_logp = completion_logprobs(policy, seqs).detach()
            ref_logp = completion_logprobs(ref, seqs).detach()
    finally:
        policy.train(was_training)

    seqs = seqs.detach()
    rewards, reasons = group_rewards(tasks, seqs, G, strict=strict)
    rewards = rewards.detach()
    advantages = group_advantages(rewards, normalize_std=normalize_std).detach()

    comp_len = old_logp.shape[1]
    mask = torch.ones_like(old_logp, dtype=torch.float32, device=seqs.device)
    if comp_len == 0:
        mask = torch.zeros((seqs.shape[0], 0), dtype=torch.float32, device=seqs.device)

    return {
        "seqs": seqs,
        "mask": mask,
        "rewards": rewards,
        "advantages": advantages,
        "old_logp": old_logp,
        "ref_logp": ref_logp,
        "reasons": reasons,
    }

# Step 19 - train_grpo
import random
import torch
import torch.nn as nn


def train_grpo(policy, ref, tasks, steps, cfg, seed=0, strict=True):
    # TODO: rollout, cfg["epochs"] clipped updates per rollout, history of float records
    rng = random.Random(seed)
    generator = torch.Generator(device=next(policy.parameters()).device).manual_seed(seed)
    opt = torch.optim.AdamW(policy.parameters(), lr=cfg["lr"])

    history = []
    ref.eval()

    for step in range(steps):
        batch = rng.sample(tasks, cfg["batch"])
        out = rollout(
            policy,
            ref,
            batch,
            cfg["group"],
            generator,
            strict=strict,
            normalize_std=cfg["normalize_std"],
        )

        last_stats = None
        last_loss = None

        policy.train()
        for _ in range(cfg["epochs"]):
            logp = completion_logprobs(policy, out["seqs"])
            loss, stats = grpo_loss(
                logp,
                out["old_logp"],
                out["ref_logp"],
                out["advantages"],
                out["mask"],
                clip_eps=cfg["clip_eps"],
                beta=cfg["beta"],
            )
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
            opt.step()

            last_loss = float(loss.detach())
            last_stats = stats

        history.append(
            {
                "step": step,
                "reward": float(out["rewards"].mean().item()),
                "loss": last_loss,
                "pg": float(last_stats["pg"]),
                "kl": float(last_stats["kl"]),
                "clip_frac": float(last_stats["clip_frac"]),
            }
        )

    return history

# Step 20 - completion_entropy
import torch
import torch.nn.functional as F


@torch.no_grad()
def completion_entropy(policy, seqs, mask):
    # TODO: masked mean entropy (nats) of the next-token distribution on generated positions
    was_training = policy.training
    policy.eval()
    try:
        logits = policy(seqs[:, :-1])
        if isinstance(logits, tuple):
            logits = logits[0]
    finally:
        policy.train(was_training)

    gen_logits = logits[:, PROMPT_LEN - 1 :].to(dtype=torch.float32)
    log_probs = F.log_softmax(gen_logits, dim=-1)
    probs = log_probs.exp()
    entropy = -(probs * log_probs).sum(dim=-1)

    mask_f = mask.to(dtype=entropy.dtype, device=entropy.device)
    denom = mask_f.sum().clamp_min(1.0)
    return float((entropy * mask_f).sum() / denom)

# Step 21 - evaluate
import torch
from collections import Counter


@torch.no_grad()
def evaluate(policy, tasks, k, generator):
    # TODO: one sampling pass -> pass1, passk, lenient_pass1, gaming, entropy, by_digits, reasons, example
    B = len(tasks)
    if B == 0 or k <= 0:
        return {
            "pass1": 0.0,
            "passk": 0.0,
            "lenient_pass1": 0.0,
            "gaming": 0.0,
            "entropy": 0.0,
            "by_digits": {},
            "reasons": {},
            "example": [],
        }

    device = next(policy.parameters()).device
    encoded = [
        torch.as_tensor(encode_task(nums, target), dtype=torch.long, device=device)
        for nums, target in tasks
    ]
    prompts = torch.stack(encoded, dim=0)

    was_training = policy.training
    policy.eval()
    try:
        seqs, _ = sample_completions(policy, prompts, k, generator)
        strict_rewards, strict_reasons = group_rewards(tasks, seqs, k, strict=True)
        lenient_rewards, _ = group_rewards(tasks, seqs, k, strict=False)

        comp_ids = seqs[:, PROMPT_LEN:]
        mask = torch.ones_like(comp_ids, dtype=torch.float32, device=device)
        entropy = completion_entropy(policy, seqs, mask)
    finally:
        policy.train(was_training)

    strict_pass = strict_rewards > 0.5
    lenient_pass = lenient_rewards > 0.5

    pass1 = float(strict_pass.to(torch.float32).mean().item())
    passk = float(strict_pass.any(dim=1).to(torch.float32).mean().item())
    lenient_pass1 = float(lenient_pass.to(torch.float32).mean().item())
    gaming = float(((lenient_pass & ~strict_pass).to(torch.float32)).mean().item())

    by_digits = {}
    for d in (1, 2, 3):
        task_indices = [i for i, (_, target) in enumerate(tasks) if len(str(target)) == d]
        if task_indices:
            sub = strict_pass[task_indices].to(torch.float32).mean().item()
            by_digits[d] = float(sub)

    total_samples = B * k
    counts = Counter(strict_reasons)
    reasons = {
        reason: round(count / total_samples, 3)
        for reason, count in counts.items()
    }

    example = list(decode_completion(comp_ids[0]))

    return {
        "pass1": pass1,
        "passk": passk,
        "lenient_pass1": lenient_pass1,
        "gaming": gaming,
        "entropy": float(entropy),
        "by_digits": by_digits,
        "reasons": reasons,
        "example": example,
    }

# Step 22 - build_base
import random
import torch


def build_base(seed=0, sft_steps=600, n_draws=4000, n_held=200):
    # TODO: seeded split, demos, policy init and pretraining; return the dict
    rng = random.Random(seed)
    train_tasks, held_tasks = task_split(rng, n_draws, n_held)
    demos = make_demos(rng, train_tasks)

    torch.manual_seed(seed)
    policy = Policy()
    sft_loss = pretrain(policy, demos, sft_steps, seed=seed)

    return {
        "policy": policy,
        "train": train_tasks,
        "held": held_tasks,
        "sft_loss": float(sft_loss),
    }

# Step 23 - run_grpo
import copy


def run_grpo(base, steps, cfg, seed=0, strict=True):
    # TODO: deep-copy the base into policy and ref, train, return the dict
    policy = copy.deepcopy(base["policy"])
    ref = copy.deepcopy(base["policy"])
    history = train_grpo(policy, ref, base["train"], steps, cfg, seed, strict)

    return {
        "policy": policy,
        "ref": ref,
        "history": history,
    }

# Step 24 - rlvr_experiment
import torch


def rlvr_experiment(seed=0, sft_steps=600, rl_steps=300, hack_steps=50, cfg=None, k=8, window=50):
    # TODO: base + evaluation, strict GRPO run, fail-open run, windowed curve; return the report
    if cfg is None:
        cfg = {
            "batch": 16,
            "group": 8,
            "lr": 3e-4,
            "beta": 0.02,
            "clip_eps": 0.2,
            "normalize_std": True,
            "epochs": 1,
        }

    base = build_base(seed, sft_steps)
    device = next(base["policy"].parameters()).device

    base_eval = evaluate(
        base["policy"],
        base["held"],
        k,
        torch.Generator(device=device).manual_seed(seed),
    )

    strict_run = run_grpo(base, rl_steps, cfg, seed, strict=True)
    strict_eval = evaluate(
        strict_run["policy"],
        base["held"],
        k,
        torch.Generator(device=device).manual_seed(seed),
    )

    hack_run = run_grpo(base, hack_steps, cfg, seed, strict=False)
    hack_eval = evaluate(
        hack_run["policy"],
        base["held"],
        k,
        torch.Generator(device=device).manual_seed(seed),
    )

    strict_hist = strict_run["history"]
    curve = []
    if window > 0:
        for start in range(0, len(strict_hist), window):
            chunk = strict_hist[start : start + window]
            if not chunk:
                continue
            end = int(chunk[-1]["step"]) + 1
            mean_reward = sum(float(rec["reward"]) for rec in chunk) / len(chunk)
            mean_kl = sum(float(rec["kl"]) for rec in chunk) / len(chunk)
            curve.append(
                {
                    "step": end,
                    "reward": float(mean_reward),
                    "kl": float(mean_kl),
                }
            )

    return {
        "base": {
            "sft_loss": float(base["sft_loss"]),
            "eval": base_eval,
        },
        "strict": {
            "history": strict_hist,
            "eval": strict_eval,
            "curve": curve,
        },
        "hack": {
            "history": hack_run["history"],
            "eval": hack_eval,
        },
        "cfg": cfg,
        "n_train": len(base["train"]),
        "n_held": len(base["held"]),
    }

