# mllm-vqa — 多模态内容安全 VLM 学习与面试备考

面向「多模态 / VLM 算法实习」岗位的**学习路线 + 八股手册 + 项目面经**。

## 📍 从这里开始
👉 **[复习路线总纲](docs/复习路线总纲.md)** — 告诉你**先学什么后学什么**，把基础八股和项目面经串成一条有依赖关系的学习路径（含按剩余天数的冲刺计划）。

## 📚 内容导航
| 文档 | 内容 |
|---|---|
| [docs/复习路线总纲.md](docs/复习路线总纲.md) | 学习顺序总纲（总入口）|
| [VLM学习路线/](VLM学习路线/) | 分层笔记 L0数学 → L1Transformer → L2VLM → L3训练微调 + 手撕代码 |
| [docs/interview_bagu.md](docs/interview_bagu.md) | 基础八股速查（26 题：架构·注意力·训练微调·数学·内容安全）|
| [docs/guardreasoner_vl_面经.md](docs/guardreasoner_vl_面经.md) | **GuardReasoner-VL 复现项目面经**（论文速查 + 35 道红队题 + 算法题 + LLM/多模态八股 + 系统设计题）|
| [scripts/smoke_test.py](scripts/smoke_test.py) | VLM bf16/int4 量化验证脚本 |

## 🎯 项目方向
复现 **GuardReasoner-VL**（NeurIPS 2025）——基于强化学习（GRPO）的推理型多模态内容安全护栏，并与 LlavaGuard / ShieldGemma 横评 + 量化部署分析。
