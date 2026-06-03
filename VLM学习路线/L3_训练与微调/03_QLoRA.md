# L3-03 QLoRA (LoRA vs QLoRA)

## 一句话
**QLoRA = 4-bit 量化基座 + LoRA**：基座权重量化到 4-bit 存储（省显存），LoRA adapter 仍 bf16 训练，前向时把 4bit 反量化到 bf16 计算。

## 三大创新
1. **NF4 (NormalFloat4)**：针对**正态分布权重**设计的最优 4bit 数据类型（权重大多近似正态）。
2. **Double Quantization（双重量化）**：对量化时产生的"量化常数"再量化一次，进一步省显存。
3. **Paged Optimizers（分页优化器）**：用统一内存，防止显存峰值 OOM。

## LoRA vs QLoRA 对比
| | 基座权重 | 显存 | 代价 |
|---|---|---|---|
| LoRA | fp16/bf16 | 中 | — |
| QLoRA | **4bit NF4** | **更省**(单卡微调65B) | 反量化开销 + 极小精度损失 |

## 一句话采分
> QLoRA 把基座量化成 4bit NF4 存储、LoRA adapter 仍 bf16 训练，三创新 NF4 + 双重量化 + 分页优化器，让单卡也能微调 65B，代价是反量化开销和极小精度损失。
