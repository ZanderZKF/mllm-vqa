# L3-01 预训练 / SFT / RLHF / DPO

## 一、三种 loss 的差异（高频）

| 阶段 | loss 算在哪 |
|---|---|
| **预训练** | 自回归，**所有 token 都算 loss** |
| **SFT** | **只对回答(response)算 loss**，把 prompt(system/问题/指令) mask 掉 (label=-100) |

**为什么 SFT 只算 response**：只想让模型学"生成回答"，不学"生成问题"；对 prompt 算 loss 反而有害。

## 二、SFT 数据 packing
把多条短样本**拼成接近 max_len 的长序列**，减 padding、提吞吐。
- **关键陷阱**：防**跨样本注意力污染**——后面的样本不能"看到"前面的样本。
- 解法：block-diagonal mask（每条样本只看自己）+ 每条 position_id 重置。现代用 FlashAttention 的 **varlen + cu_seqlens** 实现。

## 三、RLHF 三步
```
① SFT                       先有个会跟随指令的基座
② 训 Reward Model (RM)       用人类偏好对(chosen>rejected)排序, 学打分
③ PPO 强化学习               用 RM 打分优化策略, 加 KL 约束防偏离 SFT
```

## 四、DPO (Direct Preference Optimization)
**跳过 RM 和 PPO**，直接用偏好对 (chosen, rejected) 做一个**分类式 loss** 优化策略，等价于隐式奖励。
→ 更简单稳定、无需在线采样，现在很常用。

## 五、一句话采分
> 预训练所有 token 算 loss；SFT 只对 response 算、prompt 用 -100 mask 掉；RLHF = SFT→训RM→PPO(带KL约束)；DPO 跳过 RM/PPO 直接用偏好对做分类式 loss，更简单稳定。
