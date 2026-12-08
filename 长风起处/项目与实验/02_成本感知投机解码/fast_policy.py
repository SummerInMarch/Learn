"""启动成本与稳态成本分离；使用独立合成校准，避免请求内反复昂贵探测。"""
from policies import Policy


class GraphCostPolicy(Policy):
    def __init__(self, calibration, margin=.03, prior=.8, min_remaining=24, allow_stop=True):
        super().__init__("cost", margin=margin, allow_stop=allow_stop)
        self.target_cost = {int(k): v for k, v in calibration["target"].items()}
        self.direct_ms = self.target_cost[1]
        draft_cost = {int(k): v for k, v in calibration["draft"].items()}
        self.unit_draft = (draft_cost[1] + draft_cost[2]) / 2
        self.prefill_cost = {int(k): v for k, v in calibration["draft_prefill"].items()}
        self.successes, self.failures = prior * 4, (1 - prior) * 4
        self.min_remaining = min_remaining
        self.initialized = False
        self.needs_sync = True
        self.losses = 0

    def set_context(self, input_tokens, max_new_tokens):
        # 两点间插值仅作耗时先验；初始化开销与稳态每步费用分别处理。
        a, b = sorted(self.prefill_cost)
        fraction = min(1., max(0., (input_tokens - a) / (b - a)))
        self.startup_ms = max(0., self.prefill_cost[a] * (1 - fraction) + self.prefill_cost[b] * fraction - self.unit_draft)

    def choose(self, remaining):
        self.last_prediction = None
        if remaining <= 1 or (not self.initialized and remaining < self.min_remaining):
            return 0
        if self.cooldown > 0:
            self.cooldown -= 1
            return 0
        p = self.successes / (self.successes + self.failures)
        candidates = []
        for k in range(1, min(self.max_draft, remaining - 1) + 1):
            expected = 1 + sum(p ** i for i in range(1, k + 1))
            steady = (self.target_cost[k + 1] + k * self.unit_draft) / expected
            amortized = self.startup_ms / remaining if self.needs_sync else 0.
            candidates.append((steady + amortized, k))
        predicted, k = min(candidates)
        self.last_prediction = dict(accept_probability=p, ms_per_token=predicted,
                                    direct_ms=self.direct_ms, best_length=k,
                                    startup_ms=self.startup_ms if self.needs_sync else 0.)
        if self.allow_stop and predicted >= self.direct_ms * (1 - self.margin):
            self.losses += 1
            self.cooldown = min(32, 4 * 2 ** self.losses)
            self.needs_sync = True
            return 0
        return k

    def observe_timed(self, o, *, draft_prefill=False, sync_tokens=0):
        self.steps += 1
        if not o.proposed:
            self.direct_ms = self.ema(self.direct_ms, o.round_ms)
            return
        self.initialized, self.needs_sync = True, False
        self.successes = .85 * self.successes + o.accepted
        self.failures = .85 * self.failures + int(o.accepted < o.proposed)
        self.target_cost[o.proposed + 1] = self.ema(self.target_cost[o.proposed + 1], o.verify_ms)
        # 不把首轮prefill和暂停后的大块补算误算成每个草稿token的稳态价格。
        if not draft_prefill and sync_tokens <= 2:
            self.unit_draft = self.ema(self.unit_draft, o.draft_ms / o.proposed)
