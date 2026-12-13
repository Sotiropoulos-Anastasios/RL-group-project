"""Qwen receiver for the PDF setup: pretrained evaluation + a small, self-contained GRPO loop (notebook 05).

Only needs torch + transformers + peft (+ bitsandbytes for 4-bit on the GPU), so it does not depend on the
TRL version installed on Kaggle.

One update (the group's "500 optimizer updates") = one optimizer step on GROUP_WORLDS worlds x GROUP_SIZE
sampled replies (default 8 x 4 = 32 completions). Advantage = reward - mean of its group (divided by the
group std), one gradient step per batch (so the PPO ratio is 1 and no clipping is needed), plus a KL penalty
to the frozen base model (the LoRA adapter switched off).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from pdf_task import (C_VALUES, RECEIVER, Reply, build_prompt, parse_reply, play_reply, replay_all_c,
                      start_game)

SYSTEM = "You are a careful negotiator. Follow the reply format exactly."


def load_model(name: str, four_bit: bool = True, lora_r: int = 16, device_map="auto"):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {}
    if four_bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.float16,
                                                       bnb_4bit_use_double_quant=True)
        kw["dtype"] = torch.float16
    model = AutoModelForCausalLM.from_pretrained(name, device_map=device_map, **kw)
    if four_bit:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora = LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    model = get_peft_model(model, lora)
    return model, tok


def chat_text(tok, prompt: str) -> str:
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def generate(model, tok, prompts, n: int = 1, greedy: bool = False, max_new_tokens: int = 32,
             temperature: float = 1.0, batch: int = 32):
    """Returns (texts, prompt_ids, completion_ids) for each prompt repeated n times."""
    import torch
    texts = [chat_text(tok, p) for p in prompts for _ in range(n)]
    outs, comp_ids, prompt_ids = [], [], []
    model.eval()
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=not greedy,
                                 temperature=temperature if not greedy else None, top_p=1.0 if not greedy else None,
                                 top_k=None, pad_token_id=tok.pad_token_id)
        L = enc["input_ids"].shape[1]
        for j in range(gen.shape[0]):
            ids = gen[j, L:]
            ids = ids[ids != tok.pad_token_id]
            comp_ids.append(ids.cpu())
            prompt_ids.append(enc["input_ids"][j][enc["attention_mask"][j].bool()].cpu())
            outs.append(tok.decode(ids, skip_special_tokens=True))
    return outs, prompt_ids, comp_ids


def score(scenario, condition: str, text: str, c: float):
    reply = parse_reply(text)
    if reply is None:
        return 0.0, None, None
    r, g = play_reply(scenario, condition, reply, c)
    return r, reply, g


def evaluate_llm(model, tok, worlds, condition: str, c_values=C_VALUES, greedy=True, max_new_tokens=32) -> pd.DataFrame:
    """One greedy reply per world, scored for every c (the receiver never sees c)."""
    prompts = [build_prompt(start_game(s, condition)) for s in worlds]
    texts, _, _ = generate(model, tok, prompts, greedy=greedy, max_new_tokens=max_new_tokens)
    rows = []
    for s, text in zip(worlds, texts):
        reply = parse_reply(text)
        base = dict(seed=s.seed, condition=condition, text=text.strip()[:200])
        r0, g = (0.0, None) if reply is None else play_reply(s, condition, reply, 0.0)
        if g is None:
            for c in c_values:
                rows.append(dict(base, c=c, valid=False, learner_return=0.0, decision="invalid", move=None,
                                 facts=0, R_star=np.nan, learner_oracle=np.nan, Q=0.0, F=0.0, learner_U=0.0))
            continue
        rewards = replay_all_c(s, condition, reply, c_values)
        sm = g.summary(RECEIVER)
        for c in c_values:
            rows.append(dict(base, c=c, valid=True, learner_return=rewards[c], decision=sm["decision"],
                             move=reply.move, facts=len(reply.facts), R_star=sm["R_star"],
                             learner_oracle=sm["learner_oracle"], Q=sm["Q"], F=sm["F"], learner_U=sm["learner_U"]))
    return pd.DataFrame(rows)


def eval_summary(df: pd.DataFrame) -> pd.DataFrame:
    def f(d):
        dec = d.decision.value_counts(normalize=True)
        return pd.Series(dict(mean_return=d.learner_return.mean(), valid=d.valid.mean(),
                              accept_opening=dec.get("accept_opening", 0.0), counter_accepted=dec.get("counter_accepted", 0.0),
                              counter_rejected=dec.get("counter_rejected", 0.0), invalid=dec.get("invalid", 0.0),
                              R_star=d.R_star.mean(), pct_of_Rstar=d.learner_return.mean() / d.R_star.mean(),
                              Q=d.Q.mean(), F=d.F.mean(), facts=d.facts.mean()))
    return df.groupby(["condition", "c"]).apply(f).round(3).reset_index()


def _token_logps(model, prompt_ids, comp_ids, device):
    """Per-token log-probs of each completion given its prompt (padded batch). Returns (logps, mask)."""
    import torch
    seqs = [torch.cat([p, c]) for p, c in zip(prompt_ids, comp_ids)]
    L = max(len(s) for s in seqs)
    pad = 0
    ids = torch.full((len(seqs), L), pad, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    cmask = torch.zeros((len(seqs), L), dtype=torch.float)
    for i, (s, c) in enumerate(zip(seqs, comp_ids)):
        ids[i, L - len(s):] = s                       # left pad
        att[i, L - len(s):] = 1
        cmask[i, L - len(c):] = 1.0
    ids, att, cmask = ids.to(device), att.to(device), cmask.to(device)
    # completions sit at the end (left padding), so only the last K positions need logits
    K = max(len(c) for c in comp_ids) + 1
    try:
        logits = model(input_ids=ids, attention_mask=att, logits_to_keep=K).logits
    except TypeError:                                      # older transformers
        logits = model(input_ids=ids, attention_mask=att).logits
    logits = logits[:, -K:-1].float()
    logp = torch.log_softmax(logits, -1).gather(-1, ids[:, L - K + 1:, None]).squeeze(-1)
    return logp, cmask[:, L - K + 1:]


def grpo_train(model, tok, train_worlds, condition: str, c: float, run_dir, total_updates: int = 500,
               group_worlds: int = 8, group_size: int = 4, lr: float = 2e-5, beta: float = 0.02,
               micro_batch: int = 8, max_new_tokens: int = 32, temperature: float = 1.0,
               save_every: int = 50, eval_fn=None, eval_every: int = 100, seed: int = 0, time_limit_h: float = 6.0,
               prompt_fn=None, reward_fn=None, world_weights=None):
    """Resumable GRPO. Logs to run_dir/train_log.csv; adapter + optimizer state to run_dir/checkpoint.

    Optional hooks (notebook 06; defaults = notebook 05 behaviour):
      prompt_fn(scenario) -> str               prompt for a world
      reward_fn(scenario, text) -> (r, info)    training reward + dict of per-reply stats (logged as means)
      world_weights                             sampling weights over train_worlds
    """
    import torch
    run_dir = Path(run_dir); run_dir.mkdir(parents=True, exist_ok=True)
    ckpt = run_dir / "checkpoint"
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    state = dict(step=0)
    log = []
    if (ckpt / "state.json").exists():
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(model, load_file(ckpt / "adapter.safetensors"))
        opt.load_state_dict(torch.load(ckpt / "optimizer.pt", map_location="cpu"))
        state = json.loads((ckpt / "state.json").read_text())
        log = pd.read_csv(run_dir / "train_log.csv").to_dict("records")
        print(f"resumed at update {state['step']}")
    (run_dir / "config.json").write_text(json.dumps(dict(condition=condition, c=c, total_updates=total_updates,
        group_worlds=group_worlds, group_size=group_size, lr=lr, beta=beta, temperature=temperature), indent=2))
    rng = np.random.default_rng(seed + 7919 * state["step"])
    device = next(model.parameters()).device
    t_start = time.time()

    def save():
        from peft import get_peft_model_state_dict
        from safetensors.torch import save_file
        ckpt.mkdir(exist_ok=True)
        save_file({k: v.detach().cpu().contiguous() for k, v in get_peft_model_state_dict(model).items()},
                  ckpt / "adapter.safetensors")
        torch.save(opt.state_dict(), ckpt / "optimizer.pt")
        (ckpt / "state.json").write_text(json.dumps(state))
        pd.DataFrame(log).to_csv(run_dir / "train_log.csv", index=False)

    while state["step"] < total_updates:
        if (time.time() - t_start) / 3600 > time_limit_h:
            print("time limit reached"); break
        t0 = time.time()
        p = None if world_weights is None else np.asarray(world_weights, float) / np.sum(world_weights)
        worlds = [train_worlds[i] for i in rng.choice(len(train_worlds), group_worlds, replace=False, p=p)]
        prompts = [prompt_fn(s) if prompt_fn else build_prompt(start_game(s, condition)) for s in worlds]
        texts, p_ids, c_ids = generate(model, tok, prompts, n=group_size, max_new_tokens=max_new_tokens,
                                       temperature=temperature)
        extra = {}
        if reward_fn is None:
            rewards = np.array([score(worlds[k // group_size], condition, t, c)[0] for k, t in enumerate(texts)])
            valid = np.array([parse_reply(t) is not None for t in texts])
        else:
            res = [reward_fn(worlds[k // group_size], t) for k, t in enumerate(texts)]
            rewards = np.array([r for r, _ in res], float)
            infos = pd.DataFrame([i for _, i in res])
            valid = infos["valid"].to_numpy(bool)
            extra = {f"train_{k}": float(infos[k].mean()) for k in infos.columns if k != "valid"}
        R = rewards.reshape(group_worlds, group_size)
        adv = ((R - R.mean(1, keepdims=True)) / (R.std(1, keepdims=True) + 1e-4)).ravel()
        t_gen = time.time() - t0

        model.train()
        opt.zero_grad()
        n = len(texts)
        kl_sum, loss_sum = 0.0, 0.0
        keep = [k for k in range(n) if len(c_ids[k]) > 0]
        for i in range(0, len(keep), micro_batch):
            idx = keep[i:i + micro_batch]
            logp, m = _token_logps(model, [p_ids[k] for k in idx], [c_ids[k] for k in idx], device)
            with torch.no_grad(), model.disable_adapter():
                ref, _ = _token_logps(model, [p_ids[k] for k in idx], [c_ids[k] for k in idx], device)
            a = torch.tensor(adv[idx], device=device, dtype=torch.float)[:, None]
            kl = torch.exp(ref - logp) - (ref - logp) - 1        # k3 estimator, >= 0
            per_tok = -(a * logp) + beta * kl                     # ratio = 1 (one step per batch)
            loss = ((per_tok * m).sum(1) / m.sum(1).clamp(min=1)).sum() / len(keep)
            loss.backward()
            loss_sum += loss.item()
            kl_sum += ((kl.detach() * m).sum(1) / m.sum(1).clamp(min=1)).sum().item() / len(keep)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        state["step"] += 1
        row = dict(step=state["step"], reward_mean=float(rewards.mean()), reward_max=float(rewards.max()),
                   valid=float(valid.mean()), dead_groups=float((R.std(1) < 1e-6).mean()), kl=kl_sum,
                   loss=loss_sum, sec_gen=t_gen, sec_total=time.time() - t0, **extra)
        if eval_fn is not None and state["step"] % eval_every == 0:
            row.update(eval_fn(model))
        log.append(row)
        if state["step"] % 10 == 0 or state["step"] == 1:
            print(f"update {state['step']:>4}  reward {row['reward_mean']:.3f}  valid {row['valid']:.2f}  "
                  f"dead {row['dead_groups']:.2f}  kl {kl_sum:.4f}  {row['sec_total']:.1f}s/update", flush=True)
        if state["step"] % save_every == 0 or state["step"] == total_updates:
            save()
    save()
    return pd.DataFrame(log)
