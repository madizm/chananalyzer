from collections import deque
import math


def _truncate(x):
    return x if x != 0 else 1e-7


class BOLL_Metric:
    def __init__(self, ma, theta):
        self.theta = _truncate(theta)
        self.UP = ma + 2*theta
        self.DOWN = _truncate(ma - 2*theta)
        self.MID = ma


class BollModel:
    def __init__(self, N=20):
        assert N > 1
        self.N = N
        self.arr = deque()
        self._sum = 0.0
        self._sum_sq = 0.0
        self._ops = 0

    def add(self, value) -> BOLL_Metric:
        v = float(value)
        arr = self.arr
        arr.append(v)
        self._sum += v
        self._sum_sq += v * v
        if len(arr) > self.N:
            old = arr.popleft()
            self._sum -= old
            self._sum_sq -= old * old
        self._ops += 1
        if self._ops >= 256:
            self._ops = 0
            s = 0.0
            sq = 0.0
            for x in arr:
                s += x
                sq += x * x
            self._sum = s
            self._sum_sq = sq
        n = len(arr)
        ma = self._sum / n
        var = (self._sum_sq / n) - (ma * ma)
        theta = math.sqrt(var) if var > 0.0 else 0.0
        return BOLL_Metric(ma, theta)
