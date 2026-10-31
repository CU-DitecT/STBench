from __future__ import annotations

import math

import torch
from torch.optim import Optimizer


class Ranger(Optimizer):
    """RAdam + Lookahead + gradient centralization used by ST-LLM."""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        alpha: float = 0.5,
        k: int = 6,
        n_sma_threshold: int = 5,
        betas: tuple[float, float] = (0.95, 0.999),
        eps: float = 1e-5,
        weight_decay: float = 0.0,
        use_gc: bool = True,
        gc_conv_only: bool = False,
    ):
        defaults = dict(
            lr=lr,
            alpha=alpha,
            k=k,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
        )
        super().__init__(params, defaults)
        self.n_sma_threshold = n_sma_threshold
        self.alpha, self.k, self.use_gc = alpha, k, use_gc
        self.gc_threshold = 3 if gc_conv_only else 1
        self.radam_buffer = [[None, None, None] for _ in range(10)]

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                gradient = parameter.grad.float()
                if gradient.is_sparse:
                    raise RuntimeError("Ranger does not support sparse gradients")
                values = parameter.float()
                state = self.state[parameter]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(values)
                    state["exp_avg_sq"] = torch.zeros_like(values)
                    state["slow_buffer"] = parameter.detach().clone()
                average, square_average = (
                    state["exp_avg"],
                    state["exp_avg_sq"],
                )
                beta1, beta2 = group["betas"]
                if self.use_gc and gradient.dim() > self.gc_threshold:
                    gradient.add_(
                        -gradient.mean(
                            dim=tuple(range(1, gradient.dim())),
                            keepdim=True,
                        )
                    )
                state["step"] += 1
                square_average.mul_(beta2).addcmul_(
                    gradient, gradient, value=1 - beta2
                )
                average.mul_(beta1).add_(gradient, alpha=1 - beta1)
                buffered = self.radam_buffer[state["step"] % 10]
                if state["step"] == buffered[0]:
                    n_sma, step_size = buffered[1], buffered[2]
                else:
                    beta2_t = beta2 ** state["step"]
                    n_sma_max = 2 / (1 - beta2) - 1
                    n_sma = (
                        n_sma_max
                        - 2
                        * state["step"]
                        * beta2_t
                        / (1 - beta2_t)
                    )
                    if n_sma > self.n_sma_threshold:
                        step_size = math.sqrt(
                            (1 - beta2_t)
                            * (n_sma - 4)
                            / (n_sma_max - 4)
                            * (n_sma - 2)
                            / n_sma
                            * n_sma_max
                            / (n_sma_max - 2)
                        ) / (1 - beta1 ** state["step"])
                    else:
                        step_size = 1 / (1 - beta1 ** state["step"])
                    buffered[:] = state["step"], n_sma, step_size
                if group["weight_decay"]:
                    values.add_(
                        values,
                        alpha=-group["weight_decay"] * group["lr"],
                    )
                if n_sma > self.n_sma_threshold:
                    denominator = square_average.sqrt().add_(group["eps"])
                    values.addcdiv_(
                        average,
                        denominator,
                        value=-step_size * group["lr"],
                    )
                else:
                    values.add_(average, alpha=-step_size * group["lr"])
                parameter.copy_(values)
                if state["step"] % group["k"] == 0:
                    slow = state["slow_buffer"]
                    slow.add_(parameter - slow, alpha=self.alpha)
                    parameter.copy_(slow)
        return loss
