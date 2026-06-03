# L2 VLM 专属（图怎么进 LLM）

> 这一层是 **VLM 区别于纯 LLM 的护城河**，也是这个岗位被深挖最狠的地方。
> 重点不是手撕，而是**讲清"为什么这样设计"和架构演进逻辑**。

## 整体架构（先记这张图）

```
图片 → ViT视觉编码器 → projector投影 → LLM
            │              │
        patch特征      对齐到词嵌入空间
                       (MLP 或 Q-Former)
                            │
        视觉token 当成"特殊词" 拼进文本序列 → LLM 统一自注意力处理
```

## 架构演进主线（背这条链 = 第1/2/4/5题全通）

```
怎么把图喂给 LLM?

Q-Former (BLIP-2)                         LLaVA                      Qwen-VL
─────────────                            ─────                      ───────
query token + 交叉注意力                  两层 MLP 直接投影           MLP merger + 动态分辨率
压缩成固定 32 个视觉token                  不压缩, token=patch数       + M-RoPE + window attn
                                                                    把视觉处理做进架构
痛点↓                                     痛点↓                      ↓
压缩丢细节(OCR崩)、多阶段难训             token多但简单+大数据够强     高分辨率/文档/视频强
                            ──业界主流转向 MLP──►
```

## 本层文件
| 文件 | 内容 | 对应八股题 |
|---|---|---|
| `01_整体架构.md` | ViT→projector→LLM 全流程 | — |
| `02_QFormer与交叉注意力.md` | query token / 交叉注意力 / 对齐压缩 ⭐ | Q1, Q3 |
| `03_LLaVA_MLP.md` | 为什么淘汰 Q-Former 改 MLP | Q2 |
| `04_QwenVL.md` | 动态分辨率 / M-RoPE / 早融合 | Q5 |
| `05_视觉文本融合.md` | 视觉 token 怎么和文本 token 拼 | Q6 |
| `code/cross_attention.py` | 手撕交叉注意力 + 迷你 Q-Former | Q3 |

## 学完你应该能
- 一口气讲完架构演进链，每一步说出"为什么换"
- 区分交叉注意力 vs 自注意力（唯一区别：Q来自A，K/V来自B）
- 讲 Qwen 三特性并说明各自解决什么
