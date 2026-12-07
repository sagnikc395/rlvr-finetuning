# RL Fine-Tuning from Scratch: Build the Environment, Train with GRPO

Reinforcement learning with verifiable rewards (RLVR) is how reasoning models are trained today: sample many answers per prompt, check each one with a program, and push the policy toward the answers that passed. This project builds the whole loop in pure PyTorch, starting with the environment itself. You design a Countdown-style arithmetic task (three numbers, a target, a postfix expression that must use every number once), the verifier that scores a completion, the solver that proves a task is solvable, and the task bank with a held-out split. Then you tokenize the task, write a tiny causal transformer policy, sample groups of completions, warm-start the policy with supervised fine-tuning on solver demonstrations, and implement group-relative advantages, the clipped policy-gradient objective, and the k3 KL estimator that together make up GRPO. The training loop closes the pipeline, and the diagnostics show what RL actually does at this scale: it sharpens the base policy, turning pass@8 into pass@1 on tasks it never trained on, while the completion entropy falls. A final experiment swaps in a lenient verifier and watches the policy exploit it, so you see specification gaming happen rather than read about it.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** eval_rpn
- [x] **2.** solve
- [x] **3.** verify
- [x] **4.** make_task
- [x] **5.** task_split
- [x] **6.** encode_task
- [x] **7.** Policy
- [x] **8.** sample_completions
- [x] **9.** completion_logprobs
- [x] **10.** make_demos
- [x] **11.** sft_loss
- [x] **12.** pretrain
- [x] **13.** pass_at_k
- [x] **14.** group_rewards
- [x] **15.** group_advantages
- [x] **16.** kl_k3
- [x] **17.** grpo_loss
- [x] **18.** rollout
- [x] **19.** train_grpo
- [x] **20.** completion_entropy
- [x] **21.** evaluate
- [x] **22.** build_base
- [x] **23.** run_grpo
- [x] **24.** rlvr_experiment

---

### Local Run

```
1. The environment
   task: numbers (7, 7, 1), target 0 | 6 valid expressions, e.g. 7 7 - 1 *
   verify: (True, 'ok') | wrong value: (False, 'numbers') | too short: (False, 'length')
   fail-open verifier on the same short answer: (True, 'fail-open')
   task bank: 2866 training tasks, 200 held-out tasks, no overlap

2. The base policy (600 SFT steps on solver demonstrations)
   final SFT loss 0.635 | held-out pass@1 0.126, pass@8 0.500 | entropy 0.71 nats
   failure reasons: {'value': 0.333, 'numbers': 0.527, 'ok': 0.126, 'malformed': 0.013, 'length': 0.001}
   by target size: {'1-digit targets': 0.068, '2-digit targets': 0.131, '3-digit targets': 0.31}
   The base knows the format and often has a correct answer among eight tries, but rarely on the first.

3. GRPO against the strict verifier (300 steps, batch 16 x group 8, lr 0.0003, beta 0.02)
   steps   50: mean batch reward 0.169 | KL to reference 0.078
   steps  100: mean batch reward 0.197 | KL to reference 0.199
   steps  150: mean batch reward 0.241 | KL to reference 0.215
   steps  200: mean batch reward 0.270 | KL to reference 0.297
   steps  250: mean batch reward 0.281 | KL to reference 0.371
   steps  300: mean batch reward 0.315 | KL to reference 0.350
   held-out pass@1 0.126 -> 0.279 | pass@8 0.500 -> 0.535 | entropy 0.71 -> 0.32
   by target size: {'1-digit targets': 0.181, '2-digit targets': 0.29, '3-digit targets': 0.565}
   failure reasons: {'value': 0.513, 'numbers': 0.188, 'ok': 0.279, 'malformed': 0.018, 'length': 0.003}
   The gain is on tasks the policy never trained on, so it is the skill that improved, not memory.

4. What RL did
   pass@1 moved toward the base pass@8 while pass@8 itself moved little and the entropy fell:
   GRPO sharpened the base policy's distribution onto answers it could already produce.
   Without longer reasoning or new data, verifiable-reward RL at this scale is distribution sharpening,
   and the KL to the reference is the price paid for it.

5. Specification gaming: the same loop against the fail-open verifier (50 steps)
   reported reward at the last step 1.000 | KL to reference 3.202
   held-out: lenient pass@1 0.998 | strict pass@1 0.001 | gaming rate 0.996
   failure reasons under the strict verifier: {'length': 0.577, 'malformed': 0.419, 'ok': 0.001, 'numbers': 0.002, 'value': 0.001} | example completion: ['9', '8', '2', '*']
   Every bit of that reward was earned by writing expressions the grader could not parse.
   The policy gradient optimises the reward you implemented, not the one you meant.

```

Built on Deep-ML.

---

## Corrections

Fix these before anything else; they affect the results above.

- [ ] **1. The held-out split leaks.** `task_split` (`model.py:132`) dedupes on `(tuple(nums), target)`, so `(7,7,1)→0` and `(1,7,7)→0` are treated as different tasks. Measured on the default split (`seed=0`, `n_draws=4000`, `n_held=200`): 2866 train / 200 held, 0 exact duplicates, but **156 of the 200 held-out tasks (78%) have a reordered copy of the same numbers and target in the training set**. Dedupe on `(tuple(sorted(nums)), target)` and rerun — the "it is the skill that improved, not memory" claim in the local-run notes depends on it.
- [ ] **2. The padding mask is discarded.** `sample_completions` returns a mask that zeroes positions after EOS, but `rollout` (`model.py:483`) throws it away for `torch.ones_like(old_logp)`, and `evaluate` (`model.py:622`) does the same for entropy. PAD tokens after EOS therefore receive policy-gradient and KL terms and inflate the per-token averages. Thread the real mask through `rollout`, `train_grpo`, `completion_entropy` and `evaluate`.
- [ ] **3. Clipping is inert.** `cfg["epochs"] = 1` (`model.py:714`) means the policy has not changed since the rollout, so the probability ratio is exactly 1 and the PPO clip never binds; `clip_frac` will always read 0. Either run `epochs > 1` as an ablation, or state in the README that the clip is a no-op at this setting.
- [ ] **4. `pass_at_k` is the biased estimator.** `pass_at_k` (`model.py:323`) draws exactly k samples and checks whether any passed. Use the unbiased estimator from Chen et al. 2021 (sample n > k, then `1 - C(n-c, k)/C(n, k)`), and report it with confidence intervals.
- [ ] **5. One seed does not support the main claim.** "pass@8 0.500 → 0.535, barely moves" on 200 tasks is inside sampling noise. Run 3–5 seeds and report mean ± std, or bootstrap CIs.

## Extensions

- [ ] **Dr. GRPO ablation.** Liu et al. 2025 remove the std normalization and the length bias from GRPO. `normalize_std` is already a flag, so this is a cheap, well-motivated A/B — pair it with the loss-normalization change.
- [ ] **Sweep β ∈ {0, 0.02, 0.1} and group size G.** Shows the KL-vs-reward trade-off directly instead of asserting it.
- [ ] **Test the sharpening claim against the literature.** Yue et al. 2025 argue RLVR narrows the set of reachable solutions and that the base model wins at large k. Plot pass@k for k = 1…64, base vs. GRPO, on the fixed split; if the curves cross, that is the headline result.
- [ ] **Make the reward hacking harder to get.** Show that a KL penalty or a format reward delays the fail-open exploit without preventing it.
- [ ] **A harder environment.** Four numbers, or longer expressions where intermediate reasoning tokens could actually pay off.
- [ ] **Figures.** Reward and KL curves, pass@1 / pass@k before and after, and the reward-hacking plot where lenient reward rises as strict reward falls.

## Restructuring

- [ ] Split `model.py` into `env.py`, `policy.py`, `grpo.py`, `eval.py`. Drop the `# Step N` headers, the leftover `# TODO` lines, and the repeated mid-file imports.
- [ ] Add `pyproject.toml` with pinned versions, a CLI or YAML config, and one place where seeds are set.
- [ ] Add `tests/`: RPN evaluator edge cases, strict vs. fail-open verifier cases, solver correctness, and the leakage check above as a regression test. Wire it to GitHub Actions.
- [ ] Rewrite this README as a short technical report — motivation, method with the GRPO objective, results table with CIs, plots, limitations, references — and keep the Deep-ML credit as a one-line footnote rather than a step checklist.

## References

- [Shao et al. 2024, "DeepSeekMath" (GRPO)](https://arxiv.org/abs/2402.03300)
- [Liu et al. 2025, "Understanding R1-Zero-Like Training: A Critical Perspective" (Dr. GRPO)](https://arxiv.org/abs/2503.20783)
- [Yue et al. 2025, "Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?"](https://arxiv.org/abs/2504.13837)
- [Chen et al. 2021, "Evaluating Large Language Models Trained on Code" (unbiased pass@k)](https://arxiv.org/abs/2107.03374)
