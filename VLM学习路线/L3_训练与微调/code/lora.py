"""
手撕 LoRA (LoRALinear)
================================================
配套讲义: ../02_LoRA手撕.md

要点:
  - 冻结基座 base, 旁路加低秩 ΔW = B·A
  - A 高斯初始化, B 全 0  => 起点 ΔW=0, 不破坏原模型
  - 前向 h = base(x) + (α/r)·B·A·x

依赖: pip install torch
"""
import torch
import torch.nn as nn


# ============================================================
# 练习: 实现 LoRALinear
# ============================================================
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=8, alpha=16):
        super().__init__()
        self.base = base
        # 冻结基座: 不计算梯度
        for p in self.base.parameters():
            p.requires_grad = False

        d, k = base.weight.shape          # 输出维 d, 输入维 k
        # TODO 1: self.A  形状 (r, k), 高斯初始化(乘个小数如 0.01)
        # TODO 2: self.B  形状 (d, r), 全 0
        # TODO 3: self.scaling = alpha / r
        raise NotImplementedError("补完 TODO 1-3, 删掉这行")

    def forward(self, x):
        # TODO 4: return self.base(x) + self.scaling * (x @ self.A.T @ self.B.T)
        raise NotImplementedError("补完 TODO 4, 删掉这行")


# ============================================================
# 自测
# ============================================================
def _self_test():
    torch.manual_seed(0)
    base = nn.Linear(32, 64)
    lora = LoRALinear(base, r=8, alpha=16)

    x = torch.randn(4, 32)

    # 1) 起点必须 == 原模型 (因为 B=0, ΔW=0)
    assert torch.allclose(lora(x), base(x), atol=1e-6), \
        "B 初始化为 0 时, LoRA 输出应等于基座输出"

    # 2) 只有 A,B 可训, 基座冻结
    trainable = [n for n, p in lora.named_parameters() if p.requires_grad]
    assert set(trainable) == {"A", "B"}, f"可训参数应只有 A,B, 实际 {trainable}"

    # 3) 训练一步后, 输出应偏离基座 (ΔW 起作用了)
    opt = torch.optim.SGD([lora.A, lora.B], lr=0.1)
    target = torch.randn(4, 64)
    for _ in range(5):
        opt.zero_grad()
        loss = ((lora(x) - target) ** 2).mean()
        loss.backward()
        opt.step()
    assert not torch.allclose(lora(x), base(x), atol=1e-4), \
        "训练后 LoRA 输出应偏离基座"

    n_lora = lora.A.numel() + lora.B.numel()
    n_base = base.weight.numel() + base.bias.numel()
    print(f"✅ 通过! 起点=基座, 只训A/B, 训后生效")
    print(f"   LoRA 参数 {n_lora} vs 基座 {n_base}  (占比 {n_lora/n_base:.1%})")


if __name__ == "__main__":
    _self_test()


# ============================================================
# 【参考答案】
# ============================================================
# def __init__(self, base, r=8, alpha=16):
#     super().__init__()
#     self.base = base
#     for p in self.base.parameters(): p.requires_grad = False
#     d, k = base.weight.shape
#     self.A = nn.Parameter(torch.randn(r, k) * 0.01)   # 高斯
#     self.B = nn.Parameter(torch.zeros(d, r))          # 零
#     self.scaling = alpha / r
#
# def forward(self, x):
#     return self.base(x) + self.scaling * (x @ self.A.T @ self.B.T)
