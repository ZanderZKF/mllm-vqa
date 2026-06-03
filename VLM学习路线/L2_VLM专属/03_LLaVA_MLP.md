# L2-03 LLaVA 的两层 MLP（为什么业界淘汰 Q-Former）

## 一、LLaVA 怎么做
直接把 ViT 的 patch 特征用**两层 MLP** 投影到 LLM 词嵌入空间：
```
patch特征 → Linear → GELU → Linear → 视觉token (维度=词嵌入)
视觉token 数 = patch 数, 不压缩
```

## 二、为什么业界从 Q-Former 转向 MLP（高频追问）

| 维度 | Q-Former | MLP(LLaVA) |
|---|---|---|
| 复杂度 | 多阶段、难收敛、额外瓶颈 | 简单、易训、易扩展 |
| 信息 | 压成少量 query → **丢细粒度**(OCR/小字) | 保留全部 patch → **信息无损** |
| Scaling | — | "简单+大数据"胜出 |

三个核心原因：
1. **简单、易训、易扩展**：MLP 就两层，Q-Former 多阶段训练是额外瓶颈。
2. **信息无损**：Q-Former 压成 32 个会丢细粒度信息，OCR/密集文本崩；MLP 保留全部 patch。
3. **Scaling 下简单胜出**：LLaVA 证明简单 MLP + 高质量指令数据就很强；原本 Q-Former 负责的"对齐"，LLM 在大数据上自己能学到——**不需要专门的对齐模块**。

## 三、什么时候 Q-Former 仍有用
- **token 预算紧 / 视频多帧**：压缩能省大量 token，Q-Former 划算。
- **通用 VQA / 高分辨率 / OCR**：要保细节，MLP 更好。

## 四、一句话采分（"少即是多"）
> 业界淘汰 Q-Former 改用 MLP：MLP 简单易训、信息无损；Q-Former 压缩丢细节、多阶段难训；scaling 下"简单 MLP + 大数据"胜出，对齐让 LLM 自己学。
