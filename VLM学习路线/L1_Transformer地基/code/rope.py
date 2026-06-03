"""
手撕 RoPE (Rotary Position Embedding)
================================================
配套讲义: ../03_位置编码RoPE.md

核心: 对 Q/K 按绝对位置旋转, 使它们的内积只依赖相对位置 (m-n)。
验证目标: 旋转后 q_m · k_n 只跟 (m-n) 有关, 跟 m,n 各自绝对值无关。

依赖: pip install torch
"""
import torch


# ============================================================
# 练习: 实现 RoPE
# ============================================================
def build_rope_cache(seq_len, dim, base=10000.0):
    """
    预计算每个位置每个维度对的 cos/sin。
    dim 必须是偶数 (维度两两配对旋转)。
    返回 cos, sin, 形状均为 (seq_len, dim)
    """
    # TODO 1: theta_i = base ^ (-2i/dim), i=0..dim/2-1   -> (dim/2,)
    # TODO 2: 位置 pos (seq_len,) 与 theta 外积 -> 角度 (seq_len, dim/2)
    # TODO 3: 把角度沿最后一维复制两份拼成 (seq_len, dim), 返回 cos/sin
    raise NotImplementedError("补完 TODO 1-3, 删掉这行")


def rotate_half(x):
    """把后半维取负后与前半维交换: [x1,x2] -> [-x2,x1] (旋转所需)"""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x, cos, sin):
    """x: (..., seq_len, dim);  cos/sin: (seq_len, dim)"""
    # TODO 4: 返回 x*cos + rotate_half(x)*sin
    raise NotImplementedError("补完 TODO 4, 删掉这行")


# ============================================================
# 自测: 验证"内积只依赖相对位置"这一核心性质
# ============================================================
def _self_test():
    torch.manual_seed(0)
    seq_len, dim = 16, 8
    cos, sin = build_rope_cache(seq_len, dim)
    assert cos.shape == (seq_len, dim)

    q = torch.randn(dim)
    k = torch.randn(dim)
    # 把同一个 q,k 放到不同绝对位置, 但保持相对距离 = 3
    def dot_at(m, n):
        qm = apply_rope(q.unsqueeze(0), cos[m:m+1], sin[m:m+1])
        kn = apply_rope(k.unsqueeze(0), cos[n:n+1], sin[n:n+1])
        return (qm * kn).sum().item()

    d1 = dot_at(2, 5)   # 相对距离 3
    d2 = dot_at(7, 10)  # 相对距离 3
    d3 = dot_at(0, 3)   # 相对距离 3
    assert abs(d1 - d2) < 1e-4 and abs(d1 - d3) < 1e-4, \
        f"内积应只依赖相对位置, 但 {d1:.4f},{d2:.4f},{d3:.4f} 不一致"
    print(f"✅ 通过! 相对距离=3 时内积恒为 {d1:.4f} (与绝对位置无关) —— 这就是 RoPE 的精髓")


if __name__ == "__main__":
    _self_test()


# ============================================================
# 【参考答案】
# ============================================================
# def build_rope_cache(seq_len, dim, base=10000.0):
#     i = torch.arange(0, dim, 2).float()            # 0,2,4,...
#     theta = base ** (-i / dim)                     # (dim/2,)
#     pos = torch.arange(seq_len).float()            # (seq_len,)
#     ang = torch.outer(pos, theta)                  # (seq_len, dim/2)
#     ang = torch.cat([ang, ang], dim=-1)            # (seq_len, dim)
#     return ang.cos(), ang.sin()
#
# def apply_rope(x, cos, sin):
#     return x * cos + rotate_half(x) * sin
