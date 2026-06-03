"""
手撕 Self-Attention + Multi-Head Attention
================================================
配套讲义: ../01_自注意力.md, ../02_多头与MQA_GQA.md

用法:
  1) 先把下面 TODO 部分补完, 注释掉底部 import 答案那行, 自己实现
  2) 跑 `python attention.py` 看自测是否通过
  3) 卡住了再看本文件底部的【参考答案】

依赖: pip install torch
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ============================================================
# 练习 1: 手撕 scaled dot-product attention
# ============================================================
def attention(Q, K, V, mask=None):
    """
    Q, K, V: 形状 (B, h, n, d_k)   B=batch, h=头数, n=序列长, d_k=每头维度
    mask:    (n, n) 或 None, mask==0 的位置要被屏蔽 (填 -inf)
    返回:    (B, h, n, d_k)
    """
    d_k = Q.size(-1)
    # TODO 1: 算分数 scores = Q @ K^T / sqrt(d_k)        -> 形状 (B,h,n,n)
    # TODO 2: 若 mask 非空, 把 mask==0 处填 float('-inf')
    # TODO 3: 对最后一维 softmax 得到权重, 再 @ V
    raise NotImplementedError("把上面 3 个 TODO 补完, 删掉这行")


# ============================================================
# 练习 2: 手撕 Multi-Head Attention 模块
# ============================================================
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model, self.h = d_model, n_heads
        self.d_k = d_model // n_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x, mask=None):
        B, n, _ = x.shape
        # TODO 4: x -> Q,K,V, 各自 reshape 成 (B, h, n, d_k)
        #   提示: self.W_q(x).view(B, n, h, d_k).transpose(1,2)
        # TODO 5: 调用 attention(), 得到 (B,h,n,d_k)
        # TODO 6: transpose 回来并 reshape 成 (B,n,d_model), 过 W_o
        raise NotImplementedError("把 TODO 4-6 补完, 删掉这行")


# ============================================================
# 自测
# ============================================================
def _self_test():
    torch.manual_seed(0)
    B, h, n, d_k = 2, 4, 5, 8
    Q = torch.randn(B, h, n, d_k)
    out = attention(Q, Q, Q)
    assert out.shape == (B, h, n, d_k), f"attention 输出形状错: {out.shape}"

    # causal mask: 下三角为 1 (可见), 上三角为 0 (屏蔽未来)
    causal = torch.tril(torch.ones(n, n))
    out_m = attention(Q, Q, Q, mask=causal)
    assert not torch.isnan(out_m).any(), "causal mask 后出现 NaN"

    mha = MultiHeadAttention(d_model=32, n_heads=4)
    x = torch.randn(2, 6, 32)
    y = mha(x)
    assert y.shape == (2, 6, 32), f"MHA 输出形状错: {y.shape}"
    print("✅ 全部通过! 你已经会手撕 self-attention + MHA 了")


if __name__ == "__main__":
    _self_test()


# ============================================================
# 【参考答案】(自己写不出来再看)
# ============================================================
# def attention(Q, K, V, mask=None):
#     d_k = Q.size(-1)
#     scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)      # (B,h,n,n)
#     if mask is not None:
#         scores = scores.masked_fill(mask == 0, float('-inf'))
#     weights = torch.softmax(scores, dim=-1)
#     return weights @ V
#
# class MultiHeadAttention(nn.Module):  # forward 部分
#     def forward(self, x, mask=None):
#         B, n, _ = x.shape
#         def split(t):  # (B,n,d_model) -> (B,h,n,d_k)
#             return t.view(B, n, self.h, self.d_k).transpose(1, 2)
#         Q, K, V = split(self.W_q(x)), split(self.W_k(x)), split(self.W_v(x))
#         o = attention(Q, K, V, mask)                        # (B,h,n,d_k)
#         o = o.transpose(1, 2).contiguous().view(B, n, self.d_model)
#         return self.W_o(o)
