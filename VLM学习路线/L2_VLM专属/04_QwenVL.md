# L2-04 Qwen-VL 系列架构（"理解这个模型"）

## 一、通用结构
```
ViT视觉编码器 → MLP merger(投影+下采样合并相邻patch减token数) → Qwen LLM
```
注意它**不用 Q-Former**，走 MLP 路线，但用 **merger 合并相邻 2×2 patch** 来减少 token 数（比 Q-Former 简单、信息损失小）。

## 二、关键特性（背这四个）

### 1. 原生动态分辨率 (Naive Dynamic Resolution)
不强行把图 resize 到固定尺寸，而是**按原图比例切 patch**，token 数随分辨率变化。
→ 不丢失长宽比和细节 → **OCR / 文档 / 图表特别强**。

### 2. M-RoPE（多模态旋转位置编码）
把位置从 1 维扩展、**分解为 时间/高/宽 三个维度**。
→ 让模型理解图像的 **2D 空间结构**和视频的**时序**。（普通 RoPE 只有 1D 序列位置，不够表达图像/视频。）

### 3. window attention（Qwen2.5-VL）
视觉编码器**大部分层用窗口注意力**（只在局部窗口内算注意力）降低复杂度，少数层用全局注意力。→ 处理高分辨率大图时省算力。

### 4. 早融合（Qwen3.5 方向）
走**原生多模态早期融合 (early-fusion)**：文本/图像 token 从一开始就一起训练，而非"后接式"。配高效架构（Gated DeltaNet + 稀疏 MoE），小尺寸也有强视觉理解。

## 三、和 LLaVA 的根本区别（加分点）
- **LLaVA = 后接式**：视觉处理简单（固定分辨率 + MLP），靠大数据。
- **Qwen-VL = 把视觉处理做进架构**：动态分辨率、M-RoPE 是架构级设计 → 更适合**高分辨率 / 文档 / 视频**。

## 四、一句话采分
> Qwen-VL：ViT → MLP merger → Qwen LLM；靠原生动态分辨率（按比例切 patch，OCR 强）、M-RoPE（位置拆成时间/高/宽，懂 2D 与时序）、window attention（降视觉塔复杂度）把视觉处理做进架构。
