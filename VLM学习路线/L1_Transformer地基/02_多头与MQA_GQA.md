# L1-02 多头注意力 & MQA / GQA（KV cache 演进）

## 一、多头注意力 Multi-Head Attention (MHA)
单个注意力只能从一个"视角"聚合信息。多头 = **把 Q/K/V 切成 h 份，每份独立算注意力，再 concat 回来过 W_O**。

```
每个头 i:  head_i = Attention(Q_i, K_i, V_i)   # 各 d_k = d/h 维
合并:      MHA = Concat(head_1,...,head_h) · W_O
```
直觉：有的头看语法、有的头看指代、有的头看远距离依赖——**多视角并行**。

## 二、痛点：KV cache 是长序列推理的显存瓶颈
LLM 自回归生成时，每生成一个新 token 都要和**前面所有 token 的 K、V** 做注意力。为避免重复计算，把历史的 K、V **缓存**起来（KV cache）。
- 序列越长、头越多 → KV cache 越大 → **显存爆炸**，限制上下文长度和吞吐。

## 三、演进：MHA → MQA → GQA

```
MHA  每个头独立的 K/V         → KV cache 最大，质量最好
 │
MQA  所有头共享 1 组 K/V       → KV cache 暴降，推理快，质量略降
 │   (Multi-Query Attention)
 │
GQA  头分 G 组，每组共享 1 组K/V → 折中：质量≈MHA，cache≈MQA  ✅主流
     (Grouped-Query Attention)
```
- **MQA**：只有 Q 是多头，K/V 只有一份。省到极致但质量掉一点。
- **GQA**：把头分成 G 组，组内共享 K/V。`G=1` 退化成 MQA，`G=头数` 退化成 MHA。
- 现在主流模型（Llama2-70B、Llama3、Qwen 等）都用 **GQA**。

## 四、一句话采分
> KV cache 是长序列推理的显存瓶颈。MHA 每头独立 K/V 最占显存；MQA 所有头共享一组 K/V；GQA 分组共享、在质量和显存间折中，是当前主流。
