# transformer_ablation_suite.py
# 文本生成 Transformer 消融实验：Classic(Base) <-> Modern(LLaMA风格) 可开关组件
#
# ✅ 本版已按你的要求：
# - 无验证集：只用一个数据集训练（train_loader=dataset）
# - 保留 V6_ModernLLaMA
# - 修复生成测试「风」简繁不一致：prompt 级最小映射 风->風（只影响测试 prompt，不影响训练）
# - 新增训练过程可视化：保存 curves JSON + 生成 loss/ppl 曲线 PNG（每个 variant 一条线）
#
# 运行示例：
# python transformer_ablation_suite.py --data data.json --epochs 20 --max_len 128 --batch_size 8
#
# 可视化输出（默认开启）：
# results/curves.json
# results/loss_curves.png
# results/ppl_curves.png
# results/step_log.csv  （可选：按 step 记录，默认每 50 step 记录一次）

import os
import json
import time
import math
import random
import argparse
from dataclasses import dataclass
from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


# ==============================================================================
# Part 0: utils / data / tokenizer / vocab
# ==============================================================================

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_data_from_file(filepath: str, max_lines: int = 20000) -> Optional[List[str]]:
    """
    支持两种常见 json 数据：
    1) List[Dict] 其中包含 paragraphs / content / text
    2) Dict 包含 key "data"/"items" 等（尽量兜底）
    """
    if not os.path.exists(filepath):
        print(f"❌ 错误: 找不到文件 '{filepath}'")
        return None

    print(f"📂 正在读取文件: {filepath} ...")
    texts: List[str] = []
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict) and "paragraphs" in item:
                    para_list = item["paragraphs"]
                    if isinstance(para_list, list):
                        full_text = "".join([p for p in para_list if isinstance(p, str)])
                        if len(full_text.strip()) > 5:
                            texts.append(full_text.strip())
                elif isinstance(item, dict):
                    for k in ["content", "text"]:
                        if k in item and isinstance(item[k], str) and item[k].strip():
                            texts.append(item[k].strip())
                            break

                if len(texts) >= max_lines:
                    break

        elif isinstance(data, dict):
            cand = None
            for k in ["data", "items", "texts", "content"]:
                if k in data:
                    cand = data[k]
                    break
            if isinstance(cand, list):
                for item in cand:
                    if isinstance(item, str) and item.strip():
                        texts.append(item.strip())
                    elif isinstance(item, dict):
                        for kk in ["content", "text"]:
                            if kk in item and isinstance(item[kk], str) and item[kk].strip():
                                texts.append(item[kk].strip())
                                break
                    if len(texts) >= max_lines:
                        break
            else:
                for v in data.values():
                    if isinstance(v, str) and v.strip():
                        texts.append(v.strip())
                    if len(texts) >= max_lines:
                        break
        else:
            print("❌ data.json 格式不支持，请确认是 list 或 dict")
            return None

        print(f"✅ 成功加载 {len(texts)} 条文本")
        return texts

    except Exception as e:
        print(f"❌ 读取失败: {e}")
        return None


def chinese_tokenizer(text: str) -> List[str]:
    """简单中文 tokenizer：逐字 + 保留英文单词/数字串"""
    tokens = []
    buff = ""
    for ch in text:
        if "\u4e00" <= ch <= "\u9fff":
            if buff:
                tokens.append(buff)
                buff = ""
            tokens.append(ch)
        elif ch.isalnum():
            buff += ch
        else:
            if buff:
                tokens.append(buff)
                buff = ""
            if ch.strip():
                tokens.append(ch)
    if buff:
        tokens.append(buff)
    return tokens


def build_vocab(
    texts: List[str],
    tokenizer,
    vocab_size: Optional[int] = None,
    min_freq: int = 1,
    specials: Optional[List[str]] = None,
) -> Tuple[Dict[str, int], Dict[int, str]]:
    if specials is None:
        specials = ["<pad>", "<unk>", "<bos>", "<eos>"]

    counter = Counter()
    for t in texts:
        counter.update(tokenizer(t))

    items = [(w, c) for (w, c) in counter.items() if c >= min_freq]
    items.sort(key=lambda x: x[1], reverse=True)

    if vocab_size is not None:
        items = items[: max(0, vocab_size - len(specials))]

    vocab = {s: i for i, s in enumerate(specials)}
    for w, _ in items:
        if w not in vocab:
            vocab[w] = len(vocab)

    idx_to_token = {i: w for w, i in vocab.items()}
    return vocab, idx_to_token


def print_unk_ratio(texts: List[str], vocab: Dict[str, int], tokenizer):
    unk = vocab["<unk>"]
    total = 0
    unk_cnt = 0
    for t in texts[:2000]:
        toks = tokenizer(t)
        total += len(toks)
        unk_cnt += sum(1 for x in toks if vocab.get(x, unk) == unk)
    ratio = (unk_cnt / max(1, total))
    print(f"UNK占比(抽样2000条): {ratio:.2%}")


class ChineseTextDataset(Dataset):
    def __init__(self, texts: List[str], tokenizer, max_len: int, vocab: Dict[str, int]):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.vocab = vocab

        self.pad_id = vocab["<pad>"]
        self.unk_id = vocab["<unk>"]
        self.bos_id = vocab["<bos>"]
        self.eos_id = vocab["<eos>"]

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx: int):
        toks = self.tokenizer(self.texts[idx])
        ids = [self.bos_id] + [self.vocab.get(x, self.unk_id) for x in toks] + [self.eos_id]
        ids = ids[: self.max_len]
        if len(ids) < self.max_len:
            ids = ids + [self.pad_id] * (self.max_len - len(ids))
        x = torch.tensor(ids[:-1], dtype=torch.long)
        y = torch.tensor(ids[1:], dtype=torch.long)
        return x, y


# ==============================================================================
# Prompt 简繁最小映射（只用于生成测试）
# ==============================================================================

SIMPLIFIED_TO_TRAD = {
    "风": "風",
}


def normalize_prompt_text(prompt: str, vocab: Dict[str, int]) -> str:
    """仅对 prompt 做最小映射：若原字不在 vocab 而映射后在 vocab，则替换。"""
    out = []
    for ch in prompt:
        if ch in vocab:
            out.append(ch)
        else:
            ch2 = SIMPLIFIED_TO_TRAD.get(ch, ch)
            out.append(ch2 if ch2 in vocab else ch)
    return "".join(out)


# ==============================================================================
# Part 1: config
# ==============================================================================

@dataclass
class AblationConfig:
    d_model: int = 512
    n_heads: int = 16
    n_layers: int = 2048
    d_ff: int = 20
    dropout: float = 0.1
    activation: str = "gelu"

    max_len: int = 128

    norm_position: str = "post"
    norm_type: str = "layernorm"
    pos_encoding: str = "sin"
    mlp_type: str = "ffn"
    attn_impl: str = "manual"

    use_final_norm: bool = True
    weight_tying: bool = False
    embed_scale: bool = True

    use_pad_mask_in_attn: bool = True


# ==============================================================================
# Part 2: building blocks
# ==============================================================================

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(-1, keepdim=True).add(self.eps).sqrt()
        return x / rms * self.weight


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 2048, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.size(1)
        x = x + self.pe[:, :T, :]
        return self.dropout(x)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, base: int = 10000):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        self.max_seq_len_cached = 0
        self.cos_cached = None
        self.sin_cached = None

    def forward(self, seq_len: int, device: torch.device):
        if seq_len > self.max_seq_len_cached:
            t = torch.arange(seq_len, device=device).float()
            freqs = torch.einsum("i,j->ij", t, self.inv_freq.to(device))
            emb = torch.cat((freqs, freqs), dim=-1)
            self.cos_cached = emb.cos()[None, :, None, :]
            self.sin_cached = emb.sin()[None, :, None, :]
            self.max_seq_len_cached = seq_len
        return self.cos_cached[:, :seq_len, :, :].to(device), self.sin_cached[:, :seq_len, :, :].to(device)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos) + (rotate_half(x) * sin)


class FFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float, activation: str = "gelu"):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(dropout)
        self.activation = activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x)) if self.activation == "relu" else F.gelu(self.fc1(x))
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_model, d_ff)
        self.w3 = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.w1(x)) * self.w2(x)
        x = self.drop(x)
        x = self.w3(x)
        x = self.drop(x)
        return x


def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    return apply_rope(q, cos, sin), apply_rope(k, cos, sin)


class AblationCausalSelfAttention(nn.Module):
    def __init__(self, cfg: AblationConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.cfg = cfg
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads

        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)

        self.use_rope = (cfg.pos_encoding == "rope")
        self.rope = RotaryEmbedding(self.head_dim) if self.use_rope else None

    def forward(self, x: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.split(C, dim=-1)

        q = q.view(B, T, self.n_heads, self.head_dim)
        k = k.view(B, T, self.n_heads, self.head_dim)
        v = v.view(B, T, self.n_heads, self.head_dim)

        if self.use_rope and self.rope is not None:
            cos, sin = self.rope(seq_len=T, device=x.device)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if self.cfg.attn_impl == "sdpa" and hasattr(F, "scaled_dot_product_attention"):
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)

            attn_mask = None
            if self.cfg.use_pad_mask_in_attn and pad_mask is not None:
                key_valid = pad_mask.to(dtype=torch.bool)
                attn_mask = torch.zeros((B, 1, 1, T), device=x.device, dtype=q.dtype)
                attn_mask = attn_mask.masked_fill(~key_valid[:, None, None, :], float("-inf"))

            out = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attn_mask,
                dropout_p=self.cfg.dropout if self.training else 0.0,
                is_causal=True
            )
            out = out.transpose(1, 2).contiguous().view(B, T, C)
        else:
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)

            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

            causal = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
            scores = scores.masked_fill(~causal[None, None, :, :], float("-inf"))

            if self.cfg.use_pad_mask_in_attn and pad_mask is not None:
                key_valid = pad_mask.to(dtype=torch.bool)
                scores = scores.masked_fill(~key_valid[:, None, None, :], float("-inf"))

            att = F.softmax(scores, dim=-1)
            att = self.attn_drop(att)
            out = att @ v
            out = out.transpose(1, 2).contiguous().view(B, T, C)

        out = self.proj(out)
        out = self.resid_drop(out)
        return out


# ==============================================================================
# Part 3: block / LM
# ==============================================================================

class AblationTransformerBlock(nn.Module):
    def __init__(self, cfg: AblationConfig):
        super().__init__()
        self.cfg = cfg
        if cfg.norm_type == "rmsnorm":
            self.norm1 = RMSNorm(cfg.d_model)
            self.norm2 = RMSNorm(cfg.d_model)
        else:
            self.norm1 = nn.LayerNorm(cfg.d_model)
            self.norm2 = nn.LayerNorm(cfg.d_model)

        self.attn = AblationCausalSelfAttention(cfg)
        self.mlp = SwiGLU(cfg.d_model, cfg.d_ff, cfg.dropout) if cfg.mlp_type == "swiglu" else FFN(
            cfg.d_model, cfg.d_ff, cfg.dropout, activation=cfg.activation
        )
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.cfg.norm_position == "pre":
            x = x + self.drop(self.attn(self.norm1(x), pad_mask=pad_mask))
            x = x + self.drop(self.mlp(self.norm2(x)))
        else:
            x = self.norm1(x + self.drop(self.attn(x, pad_mask=pad_mask)))
            x = self.norm2(x + self.drop(self.mlp(x)))
        return x


class AblationTransformerLM(nn.Module):
    def __init__(self, vocab_size: int, pad_id: int, cfg: AblationConfig):
        super().__init__()
        self.pad_id = pad_id
        self.cfg = cfg
        self.max_len = cfg.max_len

        self.token_embedding = nn.Embedding(vocab_size, cfg.d_model, padding_idx=pad_id)
        self.embed_scale = math.sqrt(cfg.d_model) if cfg.embed_scale else 1.0

        self.pos_enc = SinusoidalPositionalEncoding(
            cfg.d_model, max_len=cfg.max_len, dropout=cfg.dropout
        ) if cfg.pos_encoding == "sin" else None

        self.blocks = nn.ModuleList([AblationTransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = (RMSNorm(cfg.d_model) if cfg.norm_type == "rmsnorm" else nn.LayerNorm(cfg.d_model)) if cfg.use_final_norm else None

        self.lm_head = nn.Linear(cfg.d_model, vocab_size, bias=False)
        if cfg.weight_tying:
            self.lm_head.weight = self.token_embedding.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor, targets: Optional[torch.Tensor] = None):
        x = self.token_embedding(input_ids) * self.embed_scale
        if self.pos_enc is not None:
            x = self.pos_enc(x)

        pad_mask = (input_ids != self.pad_id) if self.cfg.use_pad_mask_in_attn else None
        for blk in self.blocks:
            x = blk(x, pad_mask=pad_mask)

        if self.final_norm is not None:
            x = self.final_norm(x)

        logits = self.lm_head(x)

        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=self.pad_id
            )
            return loss, logits
        return logits


# ==============================================================================
# Part 4: train / generate / ckpt
# ==============================================================================

def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer,
    device: torch.device,
    epochs: int = 5,
    variant_name: str = "model",
    step_log_path: Optional[str] = None,
    step_log_every: int = 50,
):
    """只用一个数据集（无验证集），保持训练 recipe 不变。返回每个 epoch 的 train_losses。"""
    start = time.time()
    train_losses: List[float] = []

    max_mem_mb = 0.0
    is_cuda = (device.type == "cuda")

    global_step = 0
    step_log_f = None
    if step_log_path is not None:
        os.makedirs(os.path.dirname(step_log_path), exist_ok=True)
        new_file = (not os.path.exists(step_log_path))
        step_log_f = open(step_log_path, "a", encoding="utf-8")
        if new_file:
            step_log_f.write("variant,global_step,epoch,step_in_epoch,loss,ppl\n")
            step_log_f.flush()

    try:
        for ep in range(epochs):
            model.train()
            if is_cuda:
                torch.cuda.reset_peak_memory_stats(device)

            total = 0.0
            n = 0
            for step_in_epoch, (x, y) in enumerate(train_loader, start=1):
                x = x.to(device)
                y = y.to(device)

                loss, _ = model(x, y)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                total += float(loss.item())
                n += 1

                if step_log_f is not None and (global_step % step_log_every == 0):
                    l = float(loss.item())
                    step_log_f.write(f"{variant_name},{global_step},{ep+1},{step_in_epoch},{l:.6f},{math.exp(l):.6f}\n")
                    step_log_f.flush()

                global_step += 1

            train_avg = total / max(1, n)
            train_losses.append(train_avg)

            if is_cuda:
                peak = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                max_mem_mb = max(max_mem_mb, peak)

            print(f"Epoch {ep+1}/{epochs} | train_loss={train_avg:.4f} | train_ppl={math.exp(train_avg):.2f}")

    finally:
        if step_log_f is not None:
            step_log_f.close()

    return train_losses, time.time() - start, max_mem_mb


@torch.no_grad()
def generate_text(
    model: nn.Module,
    prompt: str,
    vocab: Dict[str, int],
    idx_to_token: Dict[int, str],
    tokenizer,
    device: torch.device,
    max_new_tokens: int = 40,
    temperature: float = 1.0,
    top_k: int = 40,
    ban_special: bool = True
):
    model.eval()
    pad_id = vocab.get("<pad>", 0)
    unk_id = vocab.get("<unk>", 1)
    bos_id = vocab.get("<bos>", 2)
    eos_id = vocab.get("<eos>", 3)

    prompt = normalize_prompt_text(prompt, vocab)
    prompt_tokens = tokenizer(prompt) if prompt else []
    ids = [bos_id] + [vocab.get(t, unk_id) for t in prompt_tokens]
    generated = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)

    for _ in range(max_new_tokens):
        inp = generated[:, -model.max_len:] if generated.size(1) > model.max_len else generated
        logits = model(inp)[:, -1, :] / max(1e-6, temperature)

        if ban_special:
            logits[:, pad_id] = -1e9
            logits[:, bos_id] = -1e9

        if top_k is not None and top_k > 0:
            v, _ = torch.topk(logits, k=min(top_k, logits.size(-1)))
            cutoff = v[:, -1].unsqueeze(-1)
            logits = torch.where(logits < cutoff, torch.tensor(-1e9, device=device), logits)

        probs = F.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)

        generated = torch.cat([generated, next_id], dim=1)
        if int(next_id.item()) == eos_id:
            break

    special = {pad_id, bos_id, eos_id}
    out_ids = generated[0].tolist()
    chars = [idx_to_token.get(i, "") for i in out_ids if i not in special]
    return "".join(chars)


def checkpoint_path(name: str, ckpt_dir: str = "checkpoints"):
    os.makedirs(ckpt_dir, exist_ok=True)
    return os.path.join(ckpt_dir, f"{name}.pt")


def save_checkpoint(path: str, name: str, model: nn.Module, cfg: AblationConfig,
                    vocab: Dict[str, int], idx_to_token: Dict[int, str], max_length: int, extra: Optional[dict] = None):
    ckpt = {
        "name": name,
        "cfg": cfg.__dict__,
        "model_state": model.state_dict(),
        "vocab": vocab,
        "idx_to_token": idx_to_token,
        "max_length": max_length,
        "extra": extra or {},
    }
    torch.save(ckpt, path)
    print(f"💾 已保存 checkpoint: {path}")


def load_checkpoint(path: str, map_location="cpu"):
    return torch.load(path, map_location=map_location)


# ==============================================================================
# Part 5: visualize
# ==============================================================================

def save_training_curves(curves: Dict[str, List[float]], out_dir: str):
    """
    保存：
    - curves.json (loss/ppl)
    - loss_curves.png
    - ppl_curves.png
    """
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, "curves.json")

    curves_payload = {
        "train_loss": curves,
        "train_ppl": {k: [float(math.exp(x)) for x in v] for k, v in curves.items()},
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(curves_payload, f, ensure_ascii=False, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # loss
        plt.figure()
        for name, losses in curves.items():
            xs = list(range(1, len(losses) + 1))
            plt.plot(xs, losses, label=name)
        plt.xlabel("Epoch")
        plt.ylabel("Train Loss")
        plt.title("Train Loss Curves")
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "loss_curves.png"), dpi=200)
        plt.close()

        # ppl
        plt.figure()
        for name, losses in curves.items():
            xs = list(range(1, len(losses) + 1))
            ppls = [math.exp(x) for x in losses]
            plt.plot(xs, ppls, label=name)
        plt.xlabel("Epoch")
        plt.ylabel("Train PPL")
        plt.title("Train PPL Curves")
        plt.yscale("log")
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "ppl_curves.png"), dpi=200)
        plt.close()

        print(f"📈 已保存可视化到: {out_dir}/(curves.json, loss_curves.png, ppl_curves.png)")
    except Exception as e:
        print(f"⚠️ matplotlib 绘图失败（不影响训练）：{e}")
        print(f"🧾 但已保存曲线数据: {json_path}")


# ==============================================================================
# Part 6: variants / main
# ==============================================================================

def make_variants(base: AblationConfig) -> Dict[str, AblationConfig]:
    """链路式消融：从 Base 逐步加现代组件（保留 V6_ModernLLaMA 和 V6a）。"""
    variants = {}

    variants["V0_BaseClassic"] = AblationConfig(**{
        **base.__dict__,
        "norm_position": "post",
        "norm_type": "layernorm",
        "pos_encoding": "sin",
        "mlp_type": "ffn",
        "attn_impl": "manual",
        "weight_tying": False,
        "embed_scale": True,
        "use_final_norm": False,
        "use_pad_mask_in_attn": True,
    })

    variants["V1_PreLN"] = AblationConfig(**{
        **base.__dict__,
        "norm_position": "pre",
        "norm_type": "layernorm",
        "pos_encoding": "sin",
        "mlp_type": "ffn",
        "attn_impl": "manual",
        "weight_tying": False,
        "embed_scale": True,
        "use_final_norm": True,
        "use_pad_mask_in_attn": True,
    })

    variants["V2_PreRMS"] = AblationConfig(**{
        **variants["V1_PreLN"].__dict__,
        "norm_type": "rmsnorm",
    })

    variants["V3_RoPE"] = AblationConfig(**{
        **variants["V2_PreRMS"].__dict__,
        "pos_encoding": "rope",
    })

    variants["V4_SwiGLU"] = AblationConfig(**{
        **variants["V3_RoPE"].__dict__,
        "mlp_type": "swiglu",
    })

    variants["V5_SDPA"] = AblationConfig(**{
        **variants["V4_SwiGLU"].__dict__,
        "attn_impl": "sdpa",
    })

    # V6：最接近 LLaMA：weight tying + 不使用 embed_scale（常见实现）
    variants["V6_ModernLLaMA"] = AblationConfig(**{
        **variants["V5_SDPA"].__dict__,
        "weight_tying": True,
        "embed_scale": False,
    })

    # V6a：现代组件齐全，但不做 weight tying，且保留 embed_scale（更公平比较结构本身）
    variants["V6a_ModernNoTying"] = AblationConfig(**{
        **variants["V5_SDPA"].__dict__,
        "weight_tying": False,
        "embed_scale": True,
    })

    return variants


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data.json")
    parser.add_argument("--max_lines", type=int, default=20000)
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--wd", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_train", action="store_true", help="只加载/初始化模型并做生成测试（不训练）")

    # 可视化/日志
    parser.add_argument("--out_dir", type=str, default="results", help="可视化/日志输出目录")
    parser.add_argument("--no_plot", action="store_true", help="不生成 PNG 图（仍保存 curves.json）")
    parser.add_argument("--step_log_every", type=int, default=50, help="每多少个 global step 记录一次 step_log.csv")

    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device()
    print(f"使用设备: {device}")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = args.data
    if not os.path.isabs(data_path):
        data_path = os.path.join(script_dir, data_path)

    texts = load_data_from_file(data_path, max_lines=args.max_lines)
    if not texts:
        print("❌ 未能读取到数据，请检查 data.json 路径/格式")
        return

    vocab, idx_to_token = build_vocab(texts, chinese_tokenizer, vocab_size=None)
    print(f"词表大小: {len(vocab)}")
    print_unk_ratio(texts, vocab, chinese_tokenizer)

    pad_id = vocab["<pad>"]
    dataset = ChineseTextDataset(texts, chinese_tokenizer, args.max_len, vocab)
    if len(dataset) == 0:
        print("❌ 数据集为空")
        return

    batch_size = min(args.batch_size, len(dataset))
    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)

    base_cfg = AblationConfig(
        d_model=256,
        n_heads=8,
        n_layers=4,
        d_ff=1024,
        dropout=0.1,
        activation="gelu",
        max_len=args.max_len,
    )
    variants = make_variants(base_cfg)

    ans = input("🔁 本次运行是否复用已保存的checkpoint？(y/N): ").strip().lower()
    reuse_all = (ans == "y")
    skip_train_on_reuse = True

    results = {}
    all_train_losses: Dict[str, List[float]] = {}

    os.makedirs(args.out_dir, exist_ok=True)
    step_log_path = os.path.join(args.out_dir, "step_log.csv")

    print("\n" + "=" * 80)
    print("开始消融对比实验")
    print("=" * 80)

    for name, cfg in variants.items():
        print(f"\n>>> Variant: {name}")
        print(f"    {cfg}")

        ckpt_file = checkpoint_path(name)
        model = AblationTransformerLM(vocab_size=len(vocab), pad_id=pad_id, cfg=cfg).to(device)
        params = sum(p.numel() for p in model.parameters())
        print(f"参数量: {params:,}")

        reuse = reuse_all and os.path.exists(ckpt_file)
        loaded_ok = False

        if reuse:
            ckpt = load_checkpoint(ckpt_file, map_location="cpu")
            saved_cfg = AblationConfig(**ckpt["cfg"])
            if saved_cfg.__dict__ != cfg.__dict__:
                print("⚠️ checkpoint cfg 与当前 cfg 不同，已跳过加载（避免 shape 不匹配）")
            else:
                model.load_state_dict(ckpt["model_state"], strict=True)
                loaded_ok = True
                print(f"✅ 已加载 checkpoint: {ckpt_file}")

        skip_train = (loaded_ok and skip_train_on_reuse)
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

        if (not skip_train) and (not args.no_train):
            train_losses, t_time, mem_mb = train_model(
                model,
                train_loader,
                optimizer,
                device,
                epochs=args.epochs,
                variant_name=name,
                step_log_path=step_log_path,
                step_log_every=max(1, int(args.step_log_every)),
            )
            train_ppl = float(math.exp(train_losses[-1]))
            all_train_losses[name] = train_losses
        else:
            t_time, mem_mb, train_ppl = 0.0, 0.0, float("nan")
            all_train_losses[name] = []
            if args.no_train:
                print("⏭️ 跳过训练（--no_train）")
            elif skip_train:
                print("⏭️ 已复用checkpoint，跳过训练，直接生成测试")

        save_checkpoint(
            ckpt_file, name=name, model=model, cfg=cfg,
            vocab=vocab, idx_to_token=idx_to_token, max_length=args.max_len,
            extra={"trained": (not args.no_train)}
        )

        test_prompts = ["春", "月", "山", "风"]
        samples = []
        print("生成测试:")
        for p0 in test_prompts:
            gen = generate_text(model, p0, vocab, idx_to_token, chinese_tokenizer, device)
            print(f"  Prompt: {p0} -> {gen}")
            samples.append(f"{p0}->{gen}")

        results[name] = {
            "params": params,
            "train_ppl": train_ppl,
            "time_s": t_time,
            "peak_mem_mb": mem_mb,
            "samples": samples,
        }

    print("\n" + "=" * 80)
    print("最终结果汇总")
    print("=" * 80)
    print(f"{'Variant':<18} {'Params':<12} {'TrainPPL':<10} {'Time(s)':<10} {'PeakMem(MB)':<12}")
    for name, r in results.items():
        train_ppl = r.get("train_ppl", float("nan"))
        train_ppl_str = f"{train_ppl:.2f}" if isinstance(train_ppl, float) and not math.isnan(train_ppl) else "nan"
        print(f"{name:<18} {r['params']:<12,} {train_ppl_str:<10} {r['time_s']:<10.2f} {r['peak_mem_mb']:<12.1f}")

    results_path = os.path.join(args.out_dir, "results_summary.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"🧾 已保存汇总到: {results_path}")

    if not args.no_train:
        if args.no_plot:
            json_path = os.path.join(args.out_dir, "curves.json")
            curves_payload = {
                "train_loss": all_train_losses,
                "train_ppl": {k: [float(math.exp(x)) for x in v] for k, v in all_train_losses.items()},
            }
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(curves_payload, f, ensure_ascii=False, indent=2)
            print(f"🧾 已保存曲线数据: {json_path}")
        else:
            save_training_curves(all_train_losses, args.out_dir)


if __name__ == "__main__":
    main()
