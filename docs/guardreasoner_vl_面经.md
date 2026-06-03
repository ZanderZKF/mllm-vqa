# GuardReasoner-VL 复现项目 · 内容安全 VLM 岗 面经全包

> 围绕「复现 GuardReasoner-VL（NeurIPS 2025）+ LlavaGuard/ShieldGemma 横评」这个简历项目，把整场面试备到滴水不漏。
> 结构对齐两份真实面经（牛客同岗 + 百度基模），项目深挖是大头（真实面经里占 >50% 时间）。

---

## 0. 岗位真实考察画像（基于两份真实面经）

| 环节 | 牛客(同岗) | 百度(基模/SFT-RLHF) |
|---|---|---|
| 自我介绍 | ✓ | ✓ |
| 算法题 | 机考(糖果分配类) + 现场(DP矩阵最大路径和) | 手撕 LoRA / MHA |
| **简历项目深挖** | **✓ 占一半以上时间**(技术细节/工程问题/团队分工) | ✓ 深挖项目 |
| LLM 八股 | 评估指标 / 提升推理效率与成本 / 多模态输入编码与对齐 | SFT vs RLHF / 全参 vs LoRA 显存 |
| 系统设计题 | 为大模型设计数据加载器 | — |

**结论**：项目深挖 + 算法题 + LLM/多模态八股 + 一道设计题。本文档按这个顺序备齐。

---

## 1. 自我介绍（30s–1min 模板）

> "面试官好，我是 XX。我有较扎实的深度学习与 PyTorch 基础（做过显著性检测等 CV 小模型，熟悉训练/评测全流程）。最近我聚焦**多模态内容安全**方向，复现了 NeurIPS 2025 的 **GuardReasoner-VL**——一个用**强化学习（GRPO）训练的"推理型"视觉语言安全护栏**：它不像传统 guard 直接吐 harmful/unharmful 标签，而是先生成显式推理链再判定，在 13 个安全基准上 7B 模型平均 F1 达 79.07%。我还把它和 LlavaGuard、ShieldGemma 做了横评，并在量化部署上做了 fp16 vs int4 的对比。我对 LLM/VLM 的训练范式（SFT、RLHF/GRPO）、推理优化和内容安全场景都比较熟悉，希望能在贵司这个方向继续深入。"

要点：① 亮出基础 ② 一句话点明项目（推理型 guard + GRPO + 79.07%）③ 量化部署收尾 ④ 落到岗位。

---

## 2. 算法题板块

### 2.1 糖果分配 Candy（LeetCode 135，机考考过）
n 个孩子站一排，每人有评分 ratings，每人至少 1 颗糖，**相邻中评分高的要比低的拿更多**，求最少糖果数。
**思路**：贪心**两遍扫描**——左→右保证「比左邻分高就比左邻多」；右→左保证「比右邻分高就比右邻多」，取两遍 max。
```python
def candy(ratings):
    n = len(ratings); c = [1]*n
    for i in range(1, n):
        if ratings[i] > ratings[i-1]: c[i] = c[i-1] + 1
    for i in range(n-2, -1, -1):
        if ratings[i] > ratings[i+1]: c[i] = max(c[i], c[i+1] + 1)
    return sum(c)   # O(n) 时间 O(n) 空间
```
**讲解**：一遍贪心只能满足一个方向，必须双向；取 max 保证同时满足左右两个约束。

### 2.2 DP 矩阵最大路径和（LeetCode 64 变体，现场考过）
m×n 矩阵，从左上到右下，每次只能向**右或向下**，求路径和最大。
**关键**：⚠️ **不能用贪心**（牛客那位就是贪心翻车没全对）——局部选大的不保证全局最优，必须 DP。
```python
def maxPathSum(g):
    m, n = len(g), len(g[0])
    dp = [[0]*n for _ in range(m)]
    dp[0][0] = g[0][0]
    for i in range(m):
        for j in range(n):
            if i == 0 and j == 0: continue
            up   = dp[i-1][j] if i > 0 else float('-inf')
            left = dp[i][j-1] if j > 0 else float('-inf')
            dp[i][j] = g[i][j] + max(up, left)
    return dp[m-1][n-1]   # O(mn)
```
**状态转移**：`dp[i][j] = grid[i][j] + max(dp[i-1][j], dp[i][j-1])`。可滚动数组优化到 O(n) 空间。
**为什么贪心错**：每步选当前大的，可能错过后续更大的路径；DP 记住到每格的最优子结构。

### 2.3 高频补充（顺手备）
- 接雨水(双指针/单调栈)、最长递增子序列(DP/二分)、二叉树层序、最长回文子串(中心扩展/DP)、岛屿数量(DFS/BFS)。算法别裸考翻车——**这个岗算法题不难但一定要复习**（牛客那位"没复习用贪心糊弄"是反面教材）。

---

## 3. 简历怎么写这个项目（STAR + 量化）

**项目名**：基于强化学习的推理型多模态内容安全护栏（GuardReasoner-VL 复现与横评）

**Bullet points（动词+技术+量化）**：
- 复现 NeurIPS'25 **GuardReasoner-VL**：基于 **Qwen2.5-VL-3B/7B**，两阶段训练（**GPT-4o 蒸馏推理冷启 R-SFT + 在线 GRPO**），实现"先推理（`<think>`）再判定（`<result>`）"的可解释内容安全护栏，覆盖文本/图像/图文三模态。
- 构建/复用 **123K 样本、631K 推理步**安全语料，实现 **拒绝采样难例挖掘**（123K→12K）+ **safety-aware 拼接增强**（针对"有害内容稀释"攻击）。
- 实现 **length-aware safety reward** + **动态裁剪 GRPO（去 KL）**，并复现 **Eco 变体**（token 降 ~13%、F1 仅降 ~1%）。
- 与 **LlavaGuard / ShieldGemma** 横评，在 13 个安全基准上统一标签 schema 评测；做 **fp16 vs int4 量化部署**对比（视觉塔保高精度），分析量化对**安全召回/漏检率**的影响。

> 诚实红线：简历别写"超越/SOTA"，写"复现+横评+部署分析"。能讲清细节比堆数字重要。

---

## 4. 项目深挖：GuardReasoner-VL（核心，最重）

### 4.1 论文细节速查（背熟这些数字/公式）

**定位**：纯文本版 GuardReasoner（arXiv 2501.18492）的多模态扩展；**推理型** guard（先 reason 再 moderate），区别于 LlamaGuard/LlavaGuard 的**直接分类**。
**Base & 产物**：Qwen2.5-VL-Instruct **3B / 7B**；发布 **4 个模型**：3B、3B-Eco、7B、7B-Eco。
**输入输出**：输入 {prompt, image?, response?}；输出 `<think>`推理链 R`</think><result>`判定 Y`</result>`，**Y =（prompt 危害性, response 危害性）两个二分类**。

**两阶段训练**：
| | 阶段1 R-SFT | 阶段2 在线 RL |
|---|---|---|
| 目的 | 冷启推理能力 | 强化审核推理 |
| 框架 | LLaMA-Factory，**全参**微调 | EasyR1（底层 **verl**），**GRPO** |
| 目标 | `L = -E log P_θ(R,Y\|Q,X,S)`（Eq.3，联合监督推理+标签） | `L_RL = -E[(1/G)Σ min(K_i,clip(K_i,1-B,1+B))·A_i]`（Eq.6）|
| 关键超参 | lr 5e-5、cosine、有效 batch **192**(6×8×4)、3 epoch、cutoff 2048、**ZeRO-3**、bf16 | G=**16**、temp **1.2**、max 3072、**episodes=1**、4卡、mem_util 0.5、lr 1e-6 |

**GRPO 两处改造**：① **去掉 KL 散度**（减少约束、更自由探索）② **动态裁剪** `B_s = ∏(s_total-i)/s_total · ε`，ε=0.2（**早探索晚利用**）。优势 **A_i=(r_i-mean)/std** 组内归一化，**无 critic/value 网络**。

**奖励设计**：
- 安全奖励 `r_safety = 𝕀_format × (r_prompt×0.5 + r_response×0.5)`，**𝕀_format 是乘性硬门控**（缺 `<think>/<result>` 标签则整条归零）。
- **长度感知奖励** `r = (-1 + r_safety) / min(l_norm, β)²`，**分子恒非正**；β 标准=1、**Eco=1/6**。

**数据 GuardReasoner-VLTrain**：123K 样本 / 631K 推理步；text 63799 / image 13267 / text-image 46030；源自 10 个安全数据集；图像 80/20 划出 **HarmImageTest（3295）** 新基准；推理链由 **GPT-4o label-guided 蒸馏**（给答案反推过程）。
**RL 数据**：拒绝采样（跑 4 遍取"全错"难例）→ ~12K；+ **safety-aware concatenation**（text_concat / image_merge，**"或"标签**）占 20%。
**结果**：7B 平均 **F1 = 79.07%**（13 个基准）；超 runner-up **19.27%**；Eco：token ↓12.2~13.56%、F1 ↓0.48~1.42%。

### 4.2 面试官连环追问（精选，每题：问 → 答点 → 追问预案）

#### 🔵 算法/方法面（深挖 GRPO / reward / SFT）

**Q「推理型 vs 分类型 guard 本质区别？为什么不直接用 LlavaGuard？」**
答：分类型直接吐标签，牺牲**可解释性/性能/泛化**；GuardReasoner-VL 先 `<think>` 推理再 `<result>` 判定→可审计、能识别"藏在大量无害里的少量有害"(needle-in-haystack)。**诚实补一句**：这套推理是 GPT-4o 蒸馏+GRPO 训出来的，不是涌现。
↪追问「推理是真有用还是 CoT 噱头？怎么消融？」→ ① 去 think 只训分类比 F1；② 训练留推理、推理时屏蔽 think 看是否塌；③ 把推理换成 shuffle/无关，F1 不掉=装饰；④ **关键**：要让分类基线也吃同样的数据增强，否则"推理收益"可能是"数据收益"。

**Q「为什么先 R-SFT 冷启再 RL？跳过 SFT 直接 GRPO 会怎样？」**
答：奖励有 **𝕀_format 硬门控**，base 模型几乎不会自发输出 `<think>/<result>` 结构→大批 rollout reward 恒 0→GRPO 组内 std→0、**advantage→0、梯度消失**（奖励稀疏冷启动问题）。R-SFT 先教会格式+基础推理，让 RL 起步有非零 reward、组内有方差。
↪追问「不用硬门控、改软奖励还需 SFT 吗？」→ 软门控下格式分可和正确性分互补，模型可能弃格式只猜标签，破坏可解析性；仍建议 SFT 保证起点。

**Q「从 PPO 推导 GRPO；和 DPO 根本区别？」**
答：GRPO 沿用 PPO 裁剪代理目标，但**去掉 critic/GAE**，baseline 改用**组内 G 个 rollout 的均值/标准差**，`A_i=(r_i-mean)/std`。和 DPO 区别：**DPO 离线、成对偏好、隐式奖励、无采样无 RM**；**GRPO 在线 on-policy、显式规则奖励、靠采样 G 个相对比较**。本文还去 KL + 动态 clip。
↪追问「组内 reward 全相同(全对/全错)时 advantage=0 没梯度，12K 难例会不会加剧？」→ 会，难例更易全错；靠 temp=1.2 保 rollout 多样性、混合难度组缓解。

**Q（最高区分度）「length-aware reward `r=(-1+r_safety)/min(l_norm,β)²` 逐项分析 + trap」**
答：分子 (-1+r_safety)∈[-1,0] **恒非正**。① r_safety=1（判对）→分子=0→**r=0 与长度无关**；② r_safety<1（判错）→分母越大(推理越长，β 内)惩罚越轻→**只在判错时才有动机拉长推理**；③ β 是长度饱和点，**Eco β=1/6** 让饱和提前→没动机写长 CoT→省 token。**Trap（会不会"判对摆烂、判错注水"）**：r=0 是全局最大，严格优于判错的负值，**不存在故意判错 farm 长度**的激励；"长推理"只发生在本就判不准的样本上（判不准→才多想）。
↪追问「l_norm 怎么归一化？论文没给显式公式」→ 诚实说这是**实现空白**，可能组内 min-max 或除以 max_response_length，复现需自定并说明。

**Q「为什么去掉 KL？安全场景合理吗？」**
答：KL 是信任域正则、防漂移和 reward hacking。去掉→探索更自由、可能更高 reward，但风险 reward hacking/分布漂移。安全场景能扛是因为：**规则化二值奖励**(非学习型 RM 不易 hack)、**只训 1 episode**、动态 clip 后期收紧、任务窄→漂移空间有限；靠 𝕀_format 兜底格式。
↪追问「去 KL+只训 1 episode，RL 真改变多少？会不会增益主要来自 SFT？」→ 诚实：值得实测 RL 前后行为 diff，警惕 reward hacking（推理变套话）。

#### 🟢 工程面（复现/数据/训练/部署）

**Q「R-SFT 7B 为什么全参不用 LoRA？显存大头在哪？4 卡靠什么放下？」**
答：guard 要深度改造模型行为（学"先推理再判定"新范式），全参上限高更稳，123K 数据撑得起。显存大头=**AdamW 优化器态**（fp32 的 m/v+master，7B×~12B≈84GB），远超参数(14GB)+梯度(14GB)。**ZeRO-3** 把参数/梯度/优化器态三者沿 DP 维**分片到 4 卡**(各 1/4)才放得下，代价是 all-gather 通信。
↪追问「只给 2 卡怎么降？」→ ZeRO-3+offload、grad checkpointing、降 per-device bs 加 accum、退 QLoRA；各自速度/质量代价排序。cutoff 2048 对长推理链(~5步/样本)可能不够，注意截断。

**Q「在线 RL：G=16、mem_util=0.5、episodes=1 工程含义？」**
答：G=16 rollout 是显存/吞吐大头（自回归生成）；verl/EasyR1 用 **vLLM 做 rollout 与训练 actor 共卡**，**mem_util=0.5 给 vLLM 的 KV-cache 留一半、训练态留一半**；episodes=1 表示 12K 难例只过一遍——RL 是 SFT 上的**轻量精修**而非大训练，因 rollout 极贵+防过拟合。temp=1.2 保组内多样性。
↪追问「rollout OOM/太慢先动哪个旋钮？」→ 降 G、降 max_response_length、rollout 拆独立卡；降 G 到 8 会增大 group advantage 方差。

**Q「safety-aware data concatenation 的 image_merge 你怎么实现的？」**（探测真复现 vs 只读 method）
答：**诚实承认论文没说清** image_merge（并排/上下/网格/alpha 叠加都可能）——这是**实现空白**。动机是造"少量有害藏大量无害"难例，所以要保证两图有害信息都可识别→**空间拼接(grid/side-by-side)最贴动机**，alpha 叠加破坏内容不合适。还要处理：拼接后分辨率/token 数膨胀、超 max_prompt_length(3072) 截断。
↪追问「并排拼会不会学到'看右半图'的位置捷径？超长截断把有害片段截掉成脏样本怎么办？」→ 真问题，需在自然 needle 样本上验证、控制总长。

**Q「横评怎么把 LlavaGuard/ShieldGemma 对齐成可比 F1？」**（终极探测题）
答：统一映射到 {harmful, unharmful} 二值，按 prompt/response 两类分别算 F1：LlavaGuard 类别 JSON 折叠成二值、ShieldGemma 多 policy 概率聚合+阈值化、GuardReasoner-VL 直接取 `<result>`。**关键诚实点**：ShieldGemma(v1)是**纯文本**，在图像基准上要么 N/A 要么换 ShieldGemma 2，**不能假装同台**；各 baseline 用各自官方 prompt 模板并透明报告，别给基线塞劣化模板（隐形作弊）。
↪追问「ShieldGemma 输出概率，阈值在测试集上调的吗？那对它放水、对自研不公平」→ 阈值要固定且公开，不能测试集调优。

**Q「推理型 guard 上线慢、token 贵，怎么压延迟成本？VLM 量化坑？」**
答：① vLLM/SGLang(PagedAttention+连续批处理)；② 用 **Eco 变体**(本就为成本设计)；③ max_new_tokens/停止条件；④ AWQ/GPTQ int4。**VLM 量化坑**：**视觉编码器(ViT)+投影层对量化敏感，只量化 LLM backbone、视觉塔保 fp16/bf16**，否则图像精度崩；校准集要含图文；**guard 是高召回场景，量化掉的精度可能=漏判有害，必须单独评安全召回**不能只看平均 F1。
↪追问「量化后怎么验安全召回没塌？」→ 在 harmful 子集上卡阈值测漏检率(FNR)，漏判比误判更危险。

#### 🔴 挑刺/压力面（质疑动机、抠诚实度）

**Q「你复现到哪一步？只跑了 SFT 还是 GRPO 也跑通了？F1 多少、和 79.07% 差多少、差在哪？」**（脚本党终极探测）
答（**诚实分阶段**）：R-SFT(LLaMA-Factory 全参)相对好复现；**在线 GRPO(EasyR1/verl, G=16 多卡, 去KL, 动态clip)是真正难点**(GRPO 不稳、reward 细节、12K 难例挖掘)。坦白 gap 来源：base/数据比例对不齐、GPT-4o 蒸馏无法完全复刻、RL 只 1 episode 对 seed 敏感、评测协议(模板/阈值)差异。**只跑 SFT 就说"复现了"是夸大**——RL 是性能关键来源之一。
↪追问「12K 难例是自己挖的还是用作者放的？跑几遍、什么温度、'全错'阈值？」→ 这决定是不是同一批难例，照实说。

**Q「摘要说超 runner-up 19.27%，runner-up 是谁？是不是不公平对比？」**
答：**诚实承认 runner-up 具体身份未在论文中坐实**(易把作者自家变体误读)。质疑公平性：① runner-up 是不是另一个自研变体(含金量打折)；② 基线是开箱即用还是同款数据微调过(若没吃训练数据，19.27% 主要是**数据优势非方法优势**)；③ 平均 F1 跨 13 集是否被自研占优的子集拉高。**真懂的人**会说"我会用统一协议(都不额外微调、都用官方模板)自己重测，而非直接引用 19.27%"。
↪追问「你自己测的 gap 和 19.27% 一致吗？若只有个位数差距怎么跟团队解释？」→ 如实归因(数据/协议/seed)。

**Q「平均 F1 这种聚合数字在安全评测里有什么误导？」**
答：① 13 集宏平均被小而极端子集放大或被大集稀释；② **安全任务更该看 recall/漏报率**，F1 把 precision/recall 一锅端会掩盖高漏报；③ prompt 危害 vs response 危害难度不同混平均不透明；④ 没区分 ID/OOD，跨模态泛化被平均掩盖。**应按数据集/按 prompt-response/按模态拆开报**。

**Q「refusal detection 标签问题」**（诚实度考点）
答：文本版 GuardReasoner 有 **3 标签**(prompt harm / refusal / response harm)，VL 版我跑出来的 `<result>` 是 **2 标签**(prompt+response harm)，**refusal detection 是否保留属待核实点**(应查官方权重/system prompt 而非臆断)。若真砍了，做 **over-refusal**(过度拒答)评测就不能靠 guard 自带标签，要外接 refusal 分类。
↪追问「over-refusal 维度怎么补？」→ 外接拒答分类器或从 response 文本规则判定。

### 4.3 诚实话术（没真跑通，怎么 hold 住深挖）
- **永远分阶段**：R-SFT 能讲透（配置/损失/全参/ZeRO-3），RL 坦白"在线 GRPO 是最难的，我重点理解了 reward 设计和数据构造"。
- **遇到论文空白（image_merge / l_norm 归一化 / runner-up）主动点出"这是论文没说清、复现要自定的地方"**——这比假装知道更能体现"真读懂+动过手"。
- **不臆断**：refusal 标签、runner-up 身份这类未核实点，明说"需查官方代码确认"。诚实=高分项，编细节被追问会崩。

---

## 5. LLM / 多模态八股（针对牛客真实考点）

### 5.1 LLM 性能评估指标有哪些？
- **生成质量**：困惑度 PPL、BLEU/ROUGE/METEOR(有参考)、BERTScore(语义)。
- **能力基准**：MMLU(知识)、GSM8K/MATH(推理)、HumanEval/MBPP(代码)、HELM/BIG-bench(综合)。
- **对齐/安全**：人类偏好(Arena Elo)、win-rate(LLM-as-judge)、安全召回/漏检率、over-refusal。
- **效率**：吞吐(tokens/s)、首 token 延迟、显存。
- **本项目相关**：内容安全用 **F1 / precision / recall / 误杀率(FPR) / 漏检率(FNR)**，安全场景**优先看 recall**(漏判代价高)。

### 5.2 提升 LLM 推理效率和成本的方法？
- **量化**：INT8/INT4(AWQ/GPTQ)、FP8、KV-cache 量化。
- **KV-cache 与注意力**：PagedAttention(vLLM)、FlashAttention、**MQA/GQA**(减 KV-cache)。
- **批处理/调度**：连续批处理(continuous batching)、prefill/decode 分离。
- **解码加速**：投机解码(speculative decoding)、Medusa、并行解码。
- **架构/蒸馏**：MoE(稀疏激活)、模型蒸馏、小模型+级联。
- **本项目**：Eco 变体(训练时压推理长度)、guard 走 Eco+vLLM+int4。

### 5.3 多模态大模型不同输入如何编码与对齐？（用图文检索举例）
- **编码**：图像→视觉编码器(CLIP ViT / SigLIP)出 patch 特征；文本→tokenizer+embedding；**投影层(MLP)** 把视觉特征映射到 LLM 词嵌入**同一空间**，视觉 token 与文本 token 拼成一个序列由 LLM 统一处理。
- **对齐**：① **对比学习对齐(CLIP/InfoNCE)**——图文双塔，正样本(配对图文)拉近、负样本推远，让图文在共享空间可比；② **生成式对齐**——VLM 在图文指令数据上 SFT，让 LLM 学会"看图说话"。
- **图文检索举例**：CLIP 把图和文各编码成向量，**用余弦相似度**做跨模态检索(以文搜图/以图搜文)；训练用 **InfoNCE**：一个 batch 内配对的图文相似度最大化、非配对最小化(对称交叉熵)。**这正是 GuardReasoner-VL 的 base(Qwen2.5-VL)视觉端 + 内容安全里"图文一致性/检索式审核"的基础**。

---

## 6. 系统设计题：为大模型设计数据加载器

**先问清需求**(展现工程思维)：数据规模(TB级?)、模态(纯文本/图文)、训练范式(预训练/SFT/RL)、单机还是分布式。

**核心设计点**：
1. **存储与格式**：海量数据用 **分片(shard)** + 流式格式(WebDataset/tar、Parquet、Arrow)，避免一次性载入；大文件用 mmap。
2. **流式 + 预取**：IterableDataset 流式读 + **prefetch/多 worker(num_workers)** 重叠 IO 与计算 + pin_memory 加速 H2D。
3. **分布式分片**：每个 rank/worker **不重不漏**地拿自己的分片(DistributedSampler / 按 rank 切 shard)，避免重复。
4. **打乱**：大数据用 **shuffle buffer**(流式近似打乱) 而非全局 shuffle。
5. **变长与 batching**：文本做 **packing**(拼短样本减 padding，块对角 mask 防跨样本污染) + 动态 padding；图文要处理**可变分辨率→可变视觉 token 数**，按 token 数而非样本数组 batch。
6. **多模态特有**：图像解码(CPU 瓶颈)用多进程/DALI/GPU 解码；图文对齐、缺失模态处理。
7. **容错与续训**：**可恢复(checkpoint dataloader state)**，断点续训不重复/丢数据。
8. **RL 场景**(呼应本项目)：on-policy 数据是 rollout 现采的，loader 要对接推理引擎(vLLM)产出，和训练交替。

**一句话框架**：分片存储 → 流式读取+多 worker 预取 → 分布式不重不漏 → shuffle buffer → packing/动态 batch → 多模态解码 → 可恢复容错。

---

## 7. 相关工作横评（面试常问"还了解哪些同方向工作"）

| 工作 | 出处 | 范式 | 一句话差异 |
|---|---|---|---|
| **GuardReasoner-VL**(主) | NeurIPS 2025 | 推理型 guard + GRPO | 先推理再判定，可解释+泛化 |
| **LlavaGuard** | ICML 2025 | 直接分类 guard(LLaVA) | 灵活 taxonomy + rationale，数据/代码全开源，**保底基线** |
| **ShieldGemma 2** | Google 2025.04 | 图像审核(Gemma3,4B) | 生产级、modelscope 有、3类 policy，最易部署 |
| **T2ISafety / ImageGuard** | CVPR 2025 | T2I 安全护栏(XComposer2-VL+SFT) | 数据(21GB/68K)+模型全公开，最易真复现 |
| **HySAC** | CVPR 2025 | 双曲安全 VLM(CLIP) | 几何创新，NSFW 安全检索重定向 |
| **MLLM-as-a-Judge(CLUE)** | CVPR'25 Highlight(Meta) | 零标注图像安全判别 | Constitutional AI 风格，必读标杆(无开源代码) |
| **RGCL/RA-HMD** | ACL'24/EMNLP'25 | CLIP+对比学习+检索 | 仇恨 meme 检测，对比学习路线 |

**会被追问**：① "为什么选 GuardReasoner-VL 不选 LlavaGuard？"→ 推理型可解释+对长尾稀释鲁棒+用上 RL 前沿；② "如果让你做更易落地的，你会选哪个？"→ T2ISafety/ImageGuard(数据模型全公开) 或 ShieldGemma2(modelscope 直接微调)。

---

## 8. 高危陷阱题清单（区分"真懂 vs 脚本党"，重点防）

1. **length-aware reward 全负是 bug 吗？** → 不是，GRPO 组内相对优势对 reward 平移不变(`A_i=(r_i-mean)/std`)，只看组内排序。
2. **β 推理时能切换吗？** → 不能，β 是**训练时** reward 超参，烘焙进权重；Eco 是单独训的 checkpoint，不是推理开关。
3. **image_merge 怎么合？** → 论文没说，是实现空白，要自定并说明(空间拼接最贴动机)。
4. **runner-up 是谁？19.27% 公平吗？** → 未坐实，质疑数据优势 vs 方法优势、要统一协议重测。
5. **VL 版几个输出标签？** → 我跑出来 2 个(prompt+response harm)，refusal 是否保留待核实。
6. **复现到哪步？** → 分阶段诚实：SFT 透、RL 难点重点理解；只跑 SFT 别说"复现了"。
7. **ShieldGemma 在图像基准怎么评的？** → v1 纯文本不吃图，要 N/A 或换 v2，别张冠李戴。
8. **DP 矩阵路径别用贪心** → 贪心不保证全局最优，老实写 DP。

---

> **备考优先级**：项目深挖(4) > LLM/多模态八股(5) > 算法题(2) > 设计题(6) > 横评(7)。
> 最后心法：**遇到论文空白和未核实点，主动承认比硬编更高分**——诚实+真懂细节，才是面试官要的信号。
