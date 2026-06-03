"""
手撕 交叉注意力 + 迷你 Q-Former
================================================
配套讲义: ../02_QFormer与交叉注意力.md

目标: 用一组可学习 query, 通过交叉注意力把任意数量的图像 patch
      压缩成固定 32 个视觉 token —— 这就是 Q-Former 的精髓。

依赖: pip install torch
"""
import torch
import torch.nn as nn
import math


# ============================================================
# 练习 1: 交叉注意力 (Q 来自 A, K/V 来自 B)
# ============================================================
def cross_attention(Q, K, V):
    """
    Q: (B, n_q, d)   来自序列 A (如 query tokens)
    K: (B, n_kv, d)  来自序列 B (如图像 patch)
    V: (B, n_kv, d)  来自序列 B
    返回: (B, n_q, d)   —— 注意输出长度 = n_q, 与图像 patch 数无关!
    """
    d = Q.size(-1)
    # TODO 1: scores = Q @ K^T / sqrt(d)   -> (B, n_q, n_kv)
    # TODO 2: softmax(最后一维) @ V         -> (B, n_q, d)
    raise NotImplementedError("补完 TODO 1-2, 删掉这行")


# ============================================================
# 练习 2: 迷你 Q-Former —— 把 patch 压缩成固定数量 query
# ============================================================
class MiniQFormer(nn.Module):
    def __init__(self, dim, num_query=32):
        super().__init__()
        # 可学习 query tokens: 这是模型参数, 不来自图像!
        self.query = nn.Parameter(torch.randn(num_query, dim) * 0.02)
        self.W_q = nn.Linear(dim, dim)
        self.W_k = nn.Linear(dim, dim)
        self.W_v = nn.Linear(dim, dim)

    def forward(self, image_feats):
        """
        image_feats: (B, n_patch, dim)  —— n_patch 可以是任意数 (257, 1025...)
        返回:        (B, num_query, dim) —— 永远是固定的 num_query 个!
        """
        B = image_feats.size(0)
        # TODO 3: 把 self.query 扩展到 batch -> (B, num_query, dim)
        # TODO 4: Q = W_q(query);  K = W_k(image_feats);  V = W_v(image_feats)
        # TODO 5: 返回 cross_attention(Q, K, V)
        raise NotImplementedError("补完 TODO 3-5, 删掉这行")


# ============================================================
# 自测: 核心 = 不管输入多少 patch, 输出永远 32 个 token
# ============================================================
def _self_test():
    torch.manual_seed(0)
    dim = 64
    qformer = MiniQFormer(dim, num_query=32)

    for n_patch in [257, 1025, 49]:          # 不同分辨率 -> 不同 patch 数
        feats = torch.randn(2, n_patch, dim)
        out = qformer(feats)
        assert out.shape == (2, 32, dim), \
            f"输入 {n_patch} patch, 输出应是 (2,32,{dim}), 实际 {out.shape}"
        print(f"  输入 {n_patch:>4} 个 patch  →  输出 32 个视觉token  ✓")

    print("✅ 通过! 无论多少 patch 都压成固定 32 个 —— 这就是 Q-Former '压缩'的本质")


if __name__ == "__main__":
    _self_test()


# ============================================================
# 【参考答案】
# ============================================================
# def cross_attention(Q, K, V):
#     d = Q.size(-1)
#     scores = Q @ K.transpose(-2, -1) / math.sqrt(d)
#     return torch.softmax(scores, dim=-1) @ V
#
# class MiniQFormer(nn.Module):  # forward
#     def forward(self, image_feats):
#         B = image_feats.size(0)
#         query = self.query.unsqueeze(0).expand(B, -1, -1)   # (B,num_query,dim)
#         Q = self.W_q(query)
#         K = self.W_k(image_feats)
#         V = self.W_v(image_feats)
#         return cross_attention(Q, K, V)
