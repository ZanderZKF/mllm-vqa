# L2-02 Q-Former / query token / 交叉注意力 ⭐核心

## 一张图看懂 Q-Former

```
图片 → 冻结ViT → 一堆patch特征(如257个)
                       │ (K, V)
                       ▼
   32个可学习query tokens ──(Q)──► 交叉注意力 ──► 32个视觉token ──► 喂LLM
   (模型参数,训练学出)              (含self-attn + cross-attn)
```

## 一、query tokens（查询 token）
一组**可学习的向量**（BLIP-2 里 32 个），**不来自图像**，是模型参数、训练时学出来的。
- 把它们想成 32 个"提问者"，每个带固定问题去图像里捞信息。
- 关键：**不管原图多少 patch，输出永远固定 32 个 token** → 这就是"压缩视觉 token 数"。

## 二、交叉注意力 cross-attention（必懂）
和自注意力的**唯一区别**就在 Q/K/V 的来源：

| | Q 来自 | K, V 来自 |
|---|---|---|
| 自注意力 | 同一序列 | 同一序列（自己看自己）|
| **交叉注意力** | **序列 A** | **序列 B**（A 查询 B）|

在 Q-Former 里：
- **Q = 32 个 query tokens**（提问者）
- **K, V = 图像 patch 特征**（被查询的图书馆）
- 算 `softmax(QKᵀ/√d)·V`：每个 query 对所有 patch 算相关性 → 加权聚合出它想要的视觉信息。

> 本质：**目标序列按自身需求，从源序列加权聚合相关信息。**
> 同一机制也出现在：翻译里 decoder 查 encoder、VLM 里文本查视觉。

Q-Former 内部其实有两种注意力交替：
- **self-attn**：query token 之间互相交流（分工，避免都问同一件事）。
- **cross-attn**：query token 去查图像特征（捞信息）。

## 三、Q-Former 的两大作用 = "视觉-语言对齐 + 压缩视觉token数"
- **压缩 token 数**：257 patch → 32 query token。为什么压？视觉 token 要拼进 LLM 序列，注意力是 O(n²)，token 越少越省算力（视频多帧尤其重要）。
- **视觉-语言对齐**：训练让这 32 个 token 输出"LLM 能听懂"的表示，把视觉特征翻译到接近文本词嵌入的语义空间。

## 四、代价（引出下一课）
压成 32 个会**丢细粒度信息**（OCR、小字、密集文本受损），且多阶段训练难收敛。
→ 所以业界后来改用 MLP（见 `03_LLaVA_MLP.md`）。

## 五、一句话采分
> Q-Former 用一组可学习 query token，通过交叉注意力（Q=query, K/V=图像特征）从冻结视觉编码器里提取并压缩出固定数量视觉 token，同时完成视觉-语言对齐；代价是压缩丢细节。

➡️ 手撕：`code/cross_attention.py`
