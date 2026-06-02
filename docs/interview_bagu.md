# 多模态大模型面试八股手册

> 面向「多模态/VLM 算法实习」岗位。每题结构：**核心答案（可直接背）** → *追问/加分点*。
> 覆盖：图片清单 15 题 + 千问(Qwen)模型 + 百度面经高频(手撕 LoRA/MHA、全参vs LoRA、RLHF) + 内容安全岗相关。

---

## 第一部分　多模态架构（VLM 专属，最对口、必深问）

### 1. Q-Former 原理 / 与两层 MLP 的区别 / 场景偏好
**Q-Former（BLIP-2 提出）**：一个轻量 Transformer，带一组**可学习 query tokens**（如 32 个），通过**交叉注意力**从冻结视觉编码器特征里"提取并压缩"出固定数量视觉 token 再喂 LLM。内部含 self-attn（query 间）+ cross-attn（query↔图像特征），作用是**视觉-语言对齐 + 压缩视觉 token 数**。
**两层 MLP（LLaVA）**：直接把 ViT 的 patch 特征用 2 层 MLP 投影到 LLM 词嵌入空间，**视觉 token 数 = patch 数**，不压缩。
**区别**：Q-Former 结构复杂、参数多、训练难（多阶段）、压缩会丢信息；MLP 简单、信息无损、训练易。
**偏好**：token 预算紧 / 视频多帧 → Q-Former 压缩有用；通用 VQA / 高分辨率 / OCR → MLP 保细节更好。

### 2. 为什么业界淘汰 Q-Former、改用两层 MLP
① MLP **简单、易训、易扩展**；Q-Former 多阶段难收敛、是额外瓶颈。
② Q-Former 压成少量 query 会**丢细粒度信息**（OCR、小字、密集文本受损），MLP 保留全部 patch、信息完整。
③ **Scaling 下"简单+大数据"胜出**：LLaVA 证明简单 MLP + 高质量指令数据就很强；原本 Q-Former 负责的对齐，LLM 在大数据上自己能学到。
**一句话采分点**：少即是多——简单、信息无损、可扩展。

### 3. 交叉注意力（cross-attention）如何理解
自注意力 Q/K/V 来自**同一序列**；交叉注意力 **Q 来自序列 A，K/V 来自序列 B**——让 A "查询" B 的信息。
例：Q-Former 的 query(Q) 查图像特征(K,V)；翻译里 decoder(Q) 查 encoder 输出(K,V)；VLM 里文本查视觉。
**本质**：目标序列按自身需求，从源序列加权聚合相关信息。

### 4. LLaVA vs InternVL（除 LLM、视觉编码器、训练方式外还有什么）
① **视觉编码器规模与平衡**：InternVL 把视觉塔做大（InternViT-6B）、与 LLM 规模匹配并联合训练，强调"视觉/语言参数量平衡"；LLaVA 用小的冻结 CLIP ViT-L，主要训投影层。
② **动态高分辨率**：InternVL 支持**动态切图**（dynamic tiling，大图切多个 tile）处理高清/文档；早期 LLaVA 固定分辨率（LLaVA-NeXT 才补）。
③ **视觉编码器预训练**：InternViT 自己做过 CLIP 式对比预训练、数据规模更大、阶段更多。
**总结路线**：InternVL = 大视觉塔 + 动态高分辨率 + 视觉语言规模平衡；LLaVA = 小冻结视觉 + 简单 MLP + 高质量指令数据的轻量路线。

### 5. 千问 Qwen-VL / Qwen2.5-VL / Qwen3-VL 架构（"理解这个模型"）
**通用结构**：ViT 视觉编码器 → MLP merger（投影+下采样合并相邻 patch 减 token 数）→ Qwen LLM。
**关键特性**：
- **原生动态分辨率（Naive Dynamic Resolution）**：不强行 resize 到固定尺寸，按原图比例切 patch，token 数随分辨率变 → OCR/文档/图表强。
- **M-RoPE（多模态旋转位置编码）**：把位置分解为**时间/高/宽**三维，让模型理解图像 2D 空间和视频时序。
- **window attention（Qwen2.5-VL）**：视觉编码器大部分层用窗口注意力降复杂度。
- **Qwen3.5**：走**原生多模态早期融合**（early-fusion，文本/图像 token 一起训）+ 高效架构（Gated DeltaNet + 稀疏 MoE），小尺寸也有强视觉理解。
*加分*：相比 LLaVA 的"后接式"，Qwen-VL 把视觉处理（动态分辨率、M-RoPE）做进架构，更适合高分辨率/文档/视频。

### 6. 视觉 token 怎么和文本 token 融合
视觉编码器输出 patch 特征 → projector（MLP）投影到与词嵌入**同维度**的空间 → 视觉 token 当成"特殊词"**和文本 token 拼成一个序列** → LLM 用统一的自注意力一起处理（视觉、文本互相 attend）。训练时图文混合，模型学会跨模态对齐。

---

## 第二部分　注意力 & Transformer 基础（手撕高频）

### 7. self-attention 具体怎么算（手撕）
输入 X → 线性投影 `Q=XW_Q, K=XW_K, V=XW_V`。
**`Attention = softmax(QKᵀ / √d_k) · V`**：QKᵀ 算 token 间相关性 → 除 √d_k 缩放 → softmax 归一成权重 → 加权聚合 V。
多头：Q/K/V 切 h 个头各算，concat 后过 W_O。解码器加 **causal mask**（上三角 -∞，防看未来）。复杂度 **O(n²·d)**。
```python
def attention(Q, K, V, mask=None):           # Q,K,V: (B, h, n, d_k)
    scores = Q @ K.transpose(-2,-1) / d_k**0.5
    if mask is not None: scores = scores.masked_fill(mask==0, float('-inf'))
    return torch.softmax(scores, dim=-1) @ V
```

### 8. 为什么除以 √d_k
Q、K 各维独立、方差 1 时，点积 QK 的方差 ≈ d_k，**d_k 越大点积越大** → softmax 进入**饱和区**（一个值接近 1 其余接近 0）→ 梯度极小、难训练。除 √d_k 把方差拉回 1，稳定梯度。

### 9. MHA → MQA → GQA（KV cache）
**MHA**：每头独立 Q/K/V，推理时 **KV cache 大**（每头都存 K、V）。
**MQA**：所有头**共享一组 K/V**（仅 Q 多头）→ KV cache 大降、推理快，质量略降。
**GQA**：折中——头分 G 组，**每组共享一组 K/V**。G=1 即 MQA，G=头数即 MHA。现在主流（Llama2-70B、Llama3、Qwen 等）。
**动机**：KV cache 是长序列推理的**显存瓶颈**，MQA/GQA 减小它 → 更长上下文、更高吞吐。

### 10. 位置编码 / RoPE
**为什么需要**：self-attention **置换不变**（打乱顺序结果不变），须注入位置。
**三类**：① 绝对（正弦固定 / 可学习）② 相对（注意力加相对距离偏置，T5/ALiBi）③ **RoPE**（主流）。
**RoPE 核心**：对 Q、K 按**绝对位置做旋转**（每对维度按位置角度旋转），使内积（注意力分数）**只依赖相对位置 (m−n)**——绝对位置注入、相对位置感知。
**优点**：相对位置性质好；**外推性强**（配 NTK/YaRN 插值可扩上下文）；不增参数、高效。

### 11. FlashAttention
**问题**：标准注意力要存 n×n 的 attention 矩阵，**显存 O(n²)** 且频繁读写 HBM（慢）。
**做法**：**IO-aware + 分块(tiling)**——把 Q/K/V 切块加载到片上 SRAM，在线 softmax 增量算，**不实例化完整 n×n 矩阵**；反向用**重计算**省显存。
**收益**：显存从 O(n²)→**O(n)**，速度快数倍，数值精确（非近似）。

### 12. 归一化 & 激活（LLM 必背补充）
- **LayerNorm vs RMSNorm**：LN 减均值、除标准差、再缩放平移；**RMSNorm 去掉均值中心化**，只按均方根缩放，更省算、更稳，**LLM 主流**（Llama/Qwen）。
- **Pre-Norm vs Post-Norm**：现代 LLM 用 **Pre-Norm**（norm 在子层前），训练更稳、易堆深。
- **激活 SwiGLU**：FFN 用门控 `(Swish(xW1) ⊙ xW3)W2`，比 ReLU/GELU 效果好，LLM 主流。

---

## 第三部分　训练 & 微调（核心，含手撕 LoRA）

### 13. SFT 和预训练的 loss 差异
**预训练**：自回归，**所有 token 都算 loss**。
**SFT**：只对**回答(response)**算 loss，把 prompt（system/问题/指令）**mask 掉**（label=-100）。
**为什么**：只想让模型学"生成回答"，不学"生成问题"；对 prompt 算 loss 反而有害。

### 14. LoRA（手撕：初始化 / 三参数 / 公式）
**原理**：冻结预训练权重 W₀，旁路加低秩分解 **ΔW = B·A**（A∈ℝ^{r×k}，B∈ℝ^{d×r}，r≪d,k）。
**前向**：`h = W₀x + (α/r)·B A x`，只训 A、B。
**初始化**：**A 随机高斯（kaiming），B 全 0** → 起点 ΔW=BA=0，不破坏原模型，从预训练点平滑出发。
**三参数**：① **r**（秩，控容量）② **α/lora_alpha**（缩放，实际乘 α/r）③ **lora_dropout**；外加 target_modules（注入哪些层，常 q、v 投影）。
**优势**：可训参数 <1%、省显存、adapter 可热插拔。
```python
class LoRALinear(nn.Module):
    def __init__(self, base, r=8, alpha=16):
        super().__init__(); self.base = base          # 冻结
        d, k = base.weight.shape
        self.A = nn.Parameter(torch.randn(r, k)*0.01)  # 高斯
        self.B = nn.Parameter(torch.zeros(d, r))       # 零
        self.s = alpha / r
    def forward(self, x):
        return self.base(x) + self.s * (x @ self.A.T @ self.B.T)
```

### 15. LoRA vs QLoRA
**QLoRA = 4-bit 量化基座 + LoRA**：基座权重量化到 **4-bit NF4** 存储（省显存），LoRA adapter 仍 bf16 训练，前向时 4bit 反量化到 bf16 算。
**三创新**：① **NF4**（NormalFloat4，针对正态分布权重的最优 4bit 类型）② **Double Quantization**（对量化常数再量化）③ **Paged Optimizers**（统一内存防 OOM 峰值）。
**差异**：LoRA 基座 fp16/bf16，QLoRA 基座 4bit → QLoRA 显存更省（单卡微调 65B），代价是反量化开销 + 极小精度损失。

### 16. ⭐ 全参微调 vs LoRA 的显存占用（百度面经那个坑！）
**显存四块**：模型权重 + 梯度 + 优化器状态(Adam 的 m,v) + 激活。
- **全参微调**：权重、梯度、优化器状态**全部按全参数量**算。以 Adam、fp16 混合精度估算，**≈ 16×参数量字节**（fp16权重2 + fp16梯度2 + fp32权重副本4 + Adam m/v 各4 = 16 B/param）。7B 模型 ≈ 112GB+，单卡放不下。
- **LoRA**：**基座冻结**（只占权重显存、无梯度无优化器状态），只有 **adapter（<1% 参数）有梯度和优化器状态**。显存主要是基座权重 + 少量 adapter，**省掉了"梯度+优化器状态"这两块大头**。
**一句话**：LoRA 省显存的本质不是"参数少"，而是**冻结基座 → 不存基座的梯度和优化器状态**（这两块在全参微调里占大头）。
*面经教训：被问"全参微调显存"别答成 LoRA——全参是 16×参数量级别、单卡难放，正是 LoRA/QLoRA 要解决的问题。*

### 17. SFT 数据 packing
把多条短样本**拼成接近 max_len 的长序列**，减 padding、提吞吐。
**关键**：防**跨样本注意力污染**——用 block-diagonal mask（每条样本只看自己）+ 每条 position_id 重置；否则后样本会"看到"前样本。现代用 FlashAttention 的 **varlen + cu_seqlens** 实现。

### 18. RLHF / DPO（百度基模 SFT-RLHF 岗）
**RLHF 三步**：① SFT ② 训 **Reward Model**（用人类偏好对 排序）③ **PPO** 强化学习，用 RM 打分优化策略，加 KL 约束防偏离 SFT。
**DPO（Direct Preference Optimization）**：**跳过 RM 和 PPO**，直接用偏好对 (chosen, rejected) 做一个分类式 loss 优化策略，等价于隐式奖励。更简单稳定、无需在线采样，现在很常用。

### 19. MoE（混合专家）
FFN 换成 **N 个专家 + router**，router 对每个 token 选 **top-k 个专家**（稀疏激活），只算被选专家。
**好处**：总参数大（容量大）但**每 token 实际计算少**（激活参数少），算力高效。
**难点**：负载均衡（防专家塌缩，加 aux loss）、通信开销。Qwen3.5/DeepSeek 等用 MoE。

### 20. 采样策略（生成控制）
- **temperature**：缩放 logits，T<1 更确定、T>1 更随机，T=0 贪心。
- **top-k**：只在概率最高 k 个里采样。
- **top-p（nucleus）**：累积概率达 p 的最小集合里采样（动态大小）。
- **repetition penalty**：降低已出现 token 概率，防复读。

---

## 第四部分　数学基础

### 21. 交叉熵 vs KL 散度（区别 + 计算）
熵 `H(p)=-Σ p log p`；交叉熵 `H(p,q)=-Σ p log q`；KL `D_KL(p‖q)=Σ p log(p/q)`。
**关系**：`H(p,q) = H(p) + D_KL(p‖q)`。
训练时 p 是 one-hot（H(p)=0 固定）→ **最小化交叉熵 ≡ 最小化 KL**，这就是分类/LM 用交叉熵的原因。
**区别**：KL 度量两分布差异（≥0，p=q 时 0）；都**不对称**。

### 22. 交叉熵里的"熵"是什么
`H(p)=-Σ p log p`，信息论的**不确定性度量**：分布越均匀熵越大，越接近 one-hot 越小。直觉=编码该分布样本所需最小平均比特数。在"交叉熵=熵+KL"里它是真实分布固有、训练中为常数的部分。

### 23. 矩阵的秩 / 特征值如何计算
**秩**：线性无关行（列）的最大数目。算法：高斯消元化行阶梯形数非零行；或 = **非零奇异值个数**(SVD)。
**特征值**：满足 `Av=λv`，解**特征方程 `det(A−λI)=0`**（数值上 QR 迭代）。
*加分*：特征值连乘=行列式、连加=迹；对称矩阵特征值为实；秩=非零奇异值数。LoRA 的低秩假设就是"权重更新 ΔW 是低秩的"。

---

## 第五部分　内容安全 / VLM 应用（针对新岗位）

### 24. 用 VLM 做内容安全的思路
传统：CNN 分类器输出违规概率（黑盒）。**VLM 方案**：让 VLM 输出**风险类别 + 可解释理由 + 置信度**（如"含暴力：画面有血腥武器"）——可解释、可泛化到新违规类型（zero/few-shot）、能处理图文结合的隐晦违规（如有害 meme）。微调路线：LoRA 在标注的安全数据上微调，输出结构化判定。

### 25. 内容安全的评估指标（重点）
- **准确率/精确率/召回率/F1**（按风险类别）。
- **误杀率（FPR）**：把正常内容判成违规——影响用户体验，业务很在意。
- **漏检率（FNR）**：把违规判成正常——安全风险，更致命。
- **混淆矩阵**：看各风险类互相误判。
- *安全场景常需在"高召回（少漏检）"和"低误杀"间权衡，按业务调阈值。*
- **量化的影响**：int4 压缩后**漏检率/误杀率**变化多少，是部署关键考量（本项目卖点）。

### 26. 数据自动标注（弱监督 pipeline）
用**强模型（大 VLM / 现有审核模型）做预标注** → 高置信度直接用、低置信度送人工复核 → 迭代。可用一致性（多模型投票）、主动学习（挑模型最不确定的样本标）提质。体现 JD"数据自动标注、清洗、分析"。

---

## 速记总览（考前扫一眼）
- **架构链**：ViT → projector(MLP, 淘汰 Q-Former) → LLM；视觉token拼进文本序列统一自注意力。
- **注意力链**：softmax(QKᵀ/√d_k)V → 多头 → MQA/GQA 省 KV cache → FlashAttention 省显存 → RoPE 给位置。
- **训练链**：预训练(全token loss) → SFT(只response loss, packing) → RLHF(SFT→RM→PPO)/DPO。
- **微调链**：LoRA(冻基座, ΔW=BA, B零A高斯, 省的是梯度+优化器状态) → QLoRA(4bit NF4基座)。
- **数学**：交叉熵=熵+KL；秩=非零奇异值数；特征值解 det(A−λI)=0。
- **安全**：VLM 可解释判定；指标看误杀率/漏检率；量化对安全指标的影响是工程关切。
