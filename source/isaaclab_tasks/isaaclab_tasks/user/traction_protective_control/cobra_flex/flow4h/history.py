"""synthetic_offline。按接收拍重建 M3 输入，原任务、车辆和运行全程绑定。"""
import math


_WHEELS = ("front_left", "front_right", "rear_left", "rear_right")
_COMPONENTS = ("encoder/8", "sample_age/.2", "rx_age/.2", "valid", "fresh")
FIELDS = (
    "imu_ax/9.81", "imu_yaw",
    *(f"{w}_{c}" for w in _WHEELS for c in _COMPONENTS),
    "frame_valid",
    *(w + "_prev_sent/8" for w in _WHEELS),
    *(w + "_prev_valid" for w in _WHEELS),
)


def _number(x):
    if type(x) not in (float, int):
        raise ValueError("bad_sensor_or_wire_type")
    try:
        if math.isfinite(x):
            return float(x)
    except OverflowError:
        pass
    raise ValueError("nonfinite_sensor_or_wire")


def _wheel(now, raw, last):
    v, ts, received = map(_number, raw[:3])
    valid, fresh = raw[3:]
    if any(type(b) not in (bool, int, float) or b not in (0, 1) for b in (valid, fresh)):
        raise ValueError("bad_wheel_flag")
    if not 0 <= ts <= received <= now:
        raise ValueError("noncausal_wheel")
    if not valid:
        # 本拍有记录，轮无效。保留最后有效时间戳，防止重复包变成新样本。
        return (0.,) * 5, last
    if now - ts > .2 + 1e-9:
        raise ValueError("stale_wheel")
    packet = (v, ts, received)
    if fresh:
        if last is not None and (ts <= last[1] or received < last[2]):
            raise ValueError("wheel_out_of_order")
    elif packet != last:
        raise ValueError("unmatched_cache")
    ages = (min(1., (now - t) / .2) for t in (ts, received))
    return (v / 8, *ages, 1., float(fresh)), packet


class History:
    """单一协调分支，索引即拍号。交接时不重置，也不拼接两个重叠窗口。"""

    def __init__(self, scope):
        if (type(scope) is not tuple or len(scope) != 3
                or not all(type(key) is str for key in scope) or not scope[0] or not scope[2]):
            raise ValueError("invalid_history_scope")
        self.scope = scope
        self.rows = []
        self._last = (None,) * 4
        self._complete = True

    def append(self, scope, k, rx, previous):
        """接收本拍 22 个原始可见量及上拍 FL/FR/RL/RR 实发 rad/s。整拍校验后提交。"""
        if scope != self.scope:
            raise ValueError("history_scope_mismatch")
        if type(k) is not int or k != len(self.rows):
            raise ValueError("nonconsecutive_frame")
        if type(rx) is not tuple or len(rx) != 22:
            raise ValueError("missing_or_bad_rx")
        if previous is None:
            sent = (0.,) * 8
        elif k == 0 or type(previous) is not tuple or len(previous) != 4:
            raise ValueError("bad_previous_wire")
        else:
            sent = tuple(_number(v) / 8 for v in previous) + (1.,) * 4

        sensors = [_number(rx[0]) / 9.81, _number(rx[1])]
        packets = []
        for i, last in enumerate(self._last):
            offset = 2 + i * 5
            block, packet = _wheel(k * .05, rx[offset:offset + 5], last)
            sensors.extend(block)
            packets.append(packet)
        row = (*sensors, 1., *sent)
        self.rows.append(row)
        self._last = tuple(packets)
        if k and previous is None:
            self._complete = False
        return row

    def ready(self, a):
        """完整前缀中只容许第 0 拍没有前序实发。无效轮反馈仍占一帧。"""
        return type(a) is int and a >= 40 and len(self.rows) >= a + 60 and self._complete

    def early(self, a):
        """[a-40, a+60) 每十帧按列求均值，保留 10×31 供复核。"""
        if not self.ready(a):
            raise ValueError("incomplete_history")
        return tuple(
            tuple(math.fsum(col) / 10 for col in zip(*self.rows[i:i + 10]))
            for i in range(a - 40, a + 60, 10)
        )

    def call(self, a, first):
        """为 Agent.step 提供 x, full, anchor。仅首次复制完整前缀，9 个附加量由 M3 生成。"""
        if type(first) is not bool or not self.ready(a):
            raise ValueError("incomplete_history")
        if first:
            full = tuple(self.rows)
            return full[-40:], full, a
        return (self.rows[-1],), None, a
