# L3-05 MoE / 采样策略（补充）

## 一、MoE（混合专家）
把 FFN 换成 **N 个专家 + 一个 router**：
- router 对**每个 token 选 top-k 个专家**（稀疏激活），只计算被选中的专家。
- **好处**：总参数大（容量大）但每 token 实际计算少（激活参数少）→ 算力高效。
- **难点**：
  - 负载均衡（防"专家塌缩"——所有 token 都涌向少数专家），加 **aux loss** 平衡。
  - 通信开销（专家分布在不同设备）。
- 用例：Qwen3.5 / DeepSeek 等。

## 二、采样策略（生成控制）
| 策略 | 作用 |
|---|---|
| **temperature** | 缩放 logits；T<1 更确定、T>1 更随机、T=0 贪心 |
| **top-k** | 只在概率最高的 k 个 token 里采样 |
| **top-p (nucleus)** | 累积概率达 p 的最小集合里采样（动态大小） |
| **repetition penalty** | 降低已出现 token 概率，防复读 |

## 三、一句话采分
> MoE 把 FFN 换成 N 专家 + router，每 token 只激活 top-k 专家：总参数大但计算少；难点是负载均衡(aux loss)和通信。采样靠 temperature/top-k/top-p/重复惩罚控制随机性与多样性。
