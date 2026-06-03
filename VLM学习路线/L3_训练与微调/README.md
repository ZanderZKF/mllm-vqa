# L3 训练与微调（落地工程）

> 落地必备。百度面经高频：**LoRA 手撕 + 全参微调显存账**（标星, 是个坑）。

## 主线

```
训练范式:  预训练(全token loss) → SFT(只对response算loss, packing) → RLHF/DPO(对齐人类偏好)

微调省显存: 全参微调(≈16×参数量, 单卡放不下)
              → LoRA(冻基座, ΔW=BA, 省的是"梯度+优化器状态")
              → QLoRA(基座4bit NF4量化, 单卡微调65B)

高效架构:  MoE(稀疏专家) / FlashAttention / packing / 采样策略
```

## 本层文件
| 文件 | 内容 | 手撕/标星 |
|---|---|---|
| `01_预训练SFT_RLHF.md` | 三种 loss + RLHF三步 + DPO | |
| `02_LoRA手撕.md` | 原理/初始化/三参数/公式 | ⭐手撕 |
| `03_QLoRA.md` | 4bit NF4 + 三创新 | |
| `04_显存四块账.md` | 全参 vs LoRA 显存(百度坑) | ⭐⭐标星 |
| `05_MoE_packing_采样.md` | MoE / packing / 采样策略 | |
| `code/lora.py` | 手撕 LoRALinear | ⭐手撕 |

## 学完你应该能
- 手撕 LoRALinear（B零A高斯，前向 W0x + (α/r)BAx）
- 算全参微调显存四块账（≈16×参数量），并说清 LoRA 省在哪
- 讲清预训练/SFT/RLHF 的 loss 差异
