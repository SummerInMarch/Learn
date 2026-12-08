"""每个请求独立的草稿长度策略；成本模型是可检验的工程启发式。"""
from dataclasses import dataclass
import math


@dataclass
class Observation:
    proposed: int
    accepted: int
    emitted: int
    draft_ms: float
    verify_ms: float
    round_ms: float


class Policy:
    def __init__(self, name="fixed", length=4, max_draft=8, confidence=.4,
                 margin=.05, allow_stop=True):
        if name not in ("direct", "fixed", "heuristic", "confidence", "cost"):
            raise ValueError("未知策略")
        if not 1 <= length <= max_draft <= 16:
            raise ValueError("需要 1 <= length <= max_draft <= 16")
        if not 0 <= confidence <= 1 or not 0 <= margin < 1:
            raise ValueError("非法置信度或成本余量")
        self.name, self.length, self.max_draft = name, length, max_draft
        self.confidence, self.margin, self.allow_stop = confidence, margin, allow_stop
        self.direct_ms = None
        self.draft_per_token_ms = None
        self.verify_ms = None
        self.successes, self.failures = 1., 1.
        self.probes, self.cooldown = 0, 0
        self.steps = 0
        self.last_prediction = None

    def choose(self, remaining):
        # 预留一个纠正/bonus token；短尾直接生成，避免无用草稿。
        cap = min(self.max_draft, remaining - 1)
        self.last_prediction = None
        if self.name == "direct" or cap < 1:
            return 0
        if self.name != "cost":
            return min(self.length if self.name != "confidence" else self.max_draft, cap)
        if self.steps < 3:
            return 0
        if self.cooldown > 0:
            self.cooldown -= 1
            return 0
        if self.probes < 2:
            return min(2, cap)
        p = self.successes / (self.successes + self.failures)
        estimates = []
        for k in range(1, cap + 1):
            expected = 1 + sum(p ** i for i in range(1, k + 1))
            # 单卡短块验证近似常数；外推长度加小惩罚，实测结果仍需验证。
            cost = self.verify_ms * (1 + .02 * max(0, k - 2)) + k * self.draft_per_token_ms
            estimates.append((cost / expected, k))
        predicted, k = min(estimates)
        self.last_prediction = dict(accept_probability=p, ms_per_token=predicted,
                                    direct_ms=self.direct_ms, best_length=k)
        if self.allow_stop and predicted >= self.direct_ms * (1 - self.margin):
            # 六轮后重新探测，允许恢复；草稿缓存同步开销计入下一次探测。
            self.cooldown, self.probes = 5, 1
            return 0
        return k

    def should_stop_draft(self, probability):
        return self.name == "confidence" and probability < self.confidence

    @staticmethod
    def ema(old, value):
        return value if old is None else .7 * old + .3 * value

    def observe(self, o):
        if o.emitted < 1 or o.proposed < o.accepted or o.accepted < 0:
            raise ValueError("非法观测")
        if not all(math.isfinite(v) and v >= 0 for v in (o.draft_ms, o.verify_ms, o.round_ms)):
            raise ValueError("非法耗时")
        self.steps += 1
        if o.proposed == 0:
            self.direct_ms = self.ema(self.direct_ms, o.round_ms)
        else:
            self.probes += 1
            self.successes += o.accepted
            self.failures += int(o.accepted < o.proposed)
            self.draft_per_token_ms = self.ema(self.draft_per_token_ms, o.draft_ms / o.proposed)
            # 计入验证以外的本轮控制开销，草稿同步已经属于 draft_ms。
            overhead = max(0., o.round_ms - o.draft_ms - o.verify_ms)
            self.verify_ms = self.ema(self.verify_ms, o.verify_ms + overhead)
        if self.name == "heuristic":
            self.length = min(self.max_draft, self.length + 2) if o.accepted == o.proposed else max(1, self.length - 1)
