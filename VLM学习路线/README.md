# VLM 学习路线（从 Transformer 地基到多模态）

> 面向「多模态/VLM 算法实习」。配套八股手册：`../docs/interview_bagu.md`。
> 学习方式：**抓演进主线，不要点状背诵**。每个知识点都是为了解决上一个的痛点而生。

## 一张地图

```
                  ┌─────────────────────────────────────────┐
                  │           VLM = 视觉 + 语言大模型           │
                  └─────────────────────────────────────────┘
                                     │
        ┌────────────────────────────┼────────────────────────────┐
        ▼                            ▼                            ▼
  【L1 地基】                  【L2 VLM专属】                【L3 工程/训练】
  Transformer本身              怎么把"图"塞进LLM             怎么训得动、跑得快
  · self-attention            · ViT编码图                  · 预训练/SFT/RLHF
  · QKᵀ/√d_k                  · projector(MLP/Q-Former)   · LoRA/QLoRA
  · 多头/MQA/GQA              · query token+交叉注意力      · 显存四块账
  · RoPE位置编码              · 视觉token拼进文本序列        · MoE/FlashAttn
  · RMSNorm/SwiGLU            · Qwen动态分辨率/M-RoPE       · packing/采样
```

## 三层定位

| 层 | 是什么 | 面试要求 | 你的投入 |
|---|---|---|---|
| **L1** | Transformer 注意力机制 | **必考 + 能手撕** | 会推会写，不能只背 |
| **L2** | 图怎么进 LLM（你的护城河） | 讲清"为什么这样设计" | 重理解 + 演进逻辑 |
| **L3** | 训练/微调/省显存 | LoRA 手撕、显存账会算 | 抓动机 + 核心手撕 |

## 推荐学习顺序

```
L0 数学基础(选读,1h) → L1 Transformer地基(重点,2-3天)
   → L2 VLM专属(主战场,2天) → L3 训练微调(1-2天) → 面试自测(查漏)
```

不会 Transformer 就从 **L1/01_自注意力.md** 开始，先把那张图和那条公式吃透，其余都是在它上面长出来的。

## 进度自测清单（学完打勾）

### L1 Transformer
- [ ] 能默写 `Attention = softmax(QKᵀ/√d_k)·V`，并说清每一步在干嘛
- [ ] 能解释为什么除以 √d_k（梯度饱和）
- [ ] 能讲 多头 → MQA → GQA 的演进动机（KV cache 显存）
- [ ] 能说清 RoPE 为什么需要、核心思想（旋转→只依赖相对位置）
- [ ] 跑通 `L1_Transformer地基/code/attention.py`

### L2 VLM
- [ ] 能讲 Q-Former 三件套：query token + 交叉注意力 + 对齐压缩
- [ ] 能说清交叉注意力和自注意力的唯一区别（Q来自A，K/V来自B）
- [ ] 能讲架构演进链：Q-Former → MLP(LLaVA) → Qwen-VL，每步"为什么换"
- [ ] 能讲 Qwen 三特性：动态分辨率 / M-RoPE / window attention
- [ ] 跑通 `L2_VLM专属/code/cross_attention.py`

### L3 训练
- [ ] 能手撕 LoRA（B零A高斯，省的是梯度+优化器状态）
- [ ] 能算全参微调显存四块账（≈16×参数量）
- [ ] 能讲 SFT 和预训练 loss 的区别（只对 response 算）
- [ ] 跑通 `L3_训练与微调/code/lora.py`

## 怎么用代码文件
`code/` 里的 `.py` 文件**上半部分是带 TODO 的练习骨架，下半部分是参考答案 + 自测**。
先把 TODO 补完自己跑，卡住再看答案。运行：`python xxx.py`（需要 `pip install torch`）。
