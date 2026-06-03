# L1 Transformer 地基

> 这一层是**所有 LLM/VLM 共享的底座**。面试必考，而且要求**能手撕**（默写代码）。
> 不会 Transformer 就从 `01_自注意力.md` 开始，把那条公式吃透，其余都长在它上面。

## 演进主线（背这条链，不要点状记忆）

```
self-attention  softmax(QKᵀ/√d_k)·V    ← 一切的起点：让token互相"看"
   │
   ├─ 多头(Multi-Head)              【多个视角并行】
   │
   ├─ MQA / GQA  共享KV             【痛点：KV cache 太占显存】
   │
   ├─ FlashAttention  分块计算       【痛点：n×n 矩阵显存 O(n²)】
   │
   └─ RoPE  旋转位置编码            【痛点：注意力置换不变，必须注入位置】

辅料：RMSNorm（替代LayerNorm）、SwiGLU（替代ReLU）、Pre-Norm（训练更稳）
```

## 本层文件
| 文件 | 内容 | 手撕 |
|---|---|---|
| `01_自注意力.md` | 核心公式逐步拆解 + 为什么除√d_k | ⭐ |
| `02_多头与MQA_GQA.md` | 多头机制 + KV cache 演进 | |
| `03_位置编码RoPE.md` | 为什么需要位置 + RoPE 思想 | |
| `04_归一化与激活.md` | LayerNorm/RMSNorm、Pre/Post-Norm、SwiGLU | |
| `05_FlashAttention.md` | IO-aware 分块、在线 softmax | |
| `code/attention.py` | 手撕 self-attention + 多头 | ⭐ |
| `code/rope.py` | 手撕 RoPE | |

## 学完你应该能
- 闭眼默写 `softmax(QKᵀ/√d_k)·V` 并讲清每一步
- 解释除 √d_k 的原因（梯度饱和）
- 讲清 MHA→MQA→GQA 的动机（省 KV cache）
- 说出 RoPE 的核心：旋转使内积只依赖相对位置
