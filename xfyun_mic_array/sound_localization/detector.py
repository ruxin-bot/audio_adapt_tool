"""
声音事件检测器 - 工业异常声音检测

分层设计:
  1. 特征提取: 帧级声学特征 (numpy, 无外部依赖)
  2. 基线建模: 学习"正常"环境声音特征
  3. 异常检测: 对比当前特征与基线, 偏离过大 → 异常事件

使用方式:
    detector = AnomalyDetector()
    detector.warmup(background_noise)   # 3s 环境噪声
    events = detector.process(test_audio)  # 检测异常
"""

import numpy as np
from typing import List, Optional, Tuple, Dict
from collections import deque
from dataclasses import dataclass
from enum import Enum


class EventType(str, Enum):
    IMPACT = "impact"       # 撞击/敲击/重物掉落
    HISS = "hiss"           # 嘶嘶声/气体泄漏
    RUMBLE = "rumble"       # 低频轰鸣/机械故障
    ALARM = "alarm"         # 周期性警报/蜂鸣
    SPEECH = "speech"       # 人声
    CLICK = "click"         # 点击/断裂/玻璃破碎
    UNKNOWN = "unknown"     # 未知异常


@dataclass
class AudioFeatures:
    energy: float = 0.0
    spectral_centroid: float = 0.0
    bandwidth: float = 0.0
    zcr: float = 0.0
    low_ratio: float = 0.0       # <500Hz 能量占比
    mid_ratio: float = 0.0       # 500-2000Hz
    high_ratio: float = 0.0      # >2000Hz
    spectral_rolloff: float = 0.0
    onset_strength: float = 0.0


@dataclass
class Event:
    type: EventType
    start_time: float
    end_time: float
    confidence: float
    peak_anomaly_score: float = 0.0
    angle: Optional[float] = None


class FeatureExtractor:
    """帧级声学特征 (纯numpy)"""

    def __init__(self, fs: int = 16000, n_fft: int = 512):
        self.fs = fs
        self.n_fft = n_fft
        self.window = np.hanning(n_fft)

    def extract(self, frame: np.ndarray) -> AudioFeatures:
        feat = AudioFeatures()
        frame = frame.astype(np.float64)

        # 取帧中部用于 FFT
        if len(frame) > self.n_fft:
            c = len(frame) // 2
            h = self.n_fft // 2
            seg = frame[c - h: c + h]
        elif len(frame) < self.n_fft:
            seg = np.pad(frame, (0, self.n_fft - len(frame)))
        else:
            seg = frame

        # RMS
        feat.energy = float(np.sqrt(np.mean(frame ** 2)))

        # 过零率
        feat.zcr = float(np.sum(np.abs(np.diff(np.sign(frame)))) / (2 * len(frame)))

        # FFT 特征
        fft = np.fft.rfft(seg * self.window, n=self.n_fft)
        mag = np.abs(fft)
        freqs = np.fft.rfftfreq(self.n_fft, 1 / self.fs)

        if np.sum(mag) > 0:
            feat.spectral_centroid = float(np.sum(freqs * mag) / np.sum(mag))
            feat.bandwidth = float(
                np.sqrt(np.sum(((freqs - feat.spectral_centroid) ** 2) * mag) / np.sum(mag))
            )
            cumsum = np.cumsum(mag)
            rolloff_idx = np.searchsorted(cumsum, 0.85 * cumsum[-1])
            feat.spectral_rolloff = float(freqs[min(rolloff_idx, len(freqs) - 1)])
        else:
            feat.spectral_centroid = 0.0
            feat.bandwidth = 0.0
            feat.spectral_rolloff = 0.0

        # 频带能量比
        total = np.sum(mag ** 2)
        if total > 0:
            feat.low_ratio = float(np.sum(mag[freqs < 500] ** 2) / total)
            feat.mid_ratio = float(np.sum(mag[(freqs >= 500) & (freqs < 2000)] ** 2) / total)
            feat.high_ratio = float(np.sum(mag[freqs >= 2000] ** 2) / total)

        return feat


class BaselineModel:
    """环境基线 (滑动窗口)"""

    def __init__(self, window: int = 50):
        self.window = window
        self._buf = deque(maxlen=window)

    @property
    def is_warm(self):
        return len(self._buf) >= self.window

    def update(self, feat: AudioFeatures):
        """加入一帧特征到基线"""
        self._buf.append(feat)

    def mean_std(self, attr: str):
        """基线中某特征的均值和标准差"""
        vals = np.array([getattr(f, attr) for f in self._buf])
        return float(np.mean(vals)), float(np.std(vals) + 1e-15)

    def anomaly_score(self, feat: AudioFeatures) -> Tuple[float, Dict[str, float]]:
        """返回 (总分, 各特征z-score)"""
        if not self.is_warm:
            return 0.0, {}

        attrs = ['energy', 'spectral_centroid', 'bandwidth', 'zcr',
                 'low_ratio', 'mid_ratio', 'high_ratio']
        z_scores = {}
        total = 0.0
        for attr in attrs:
            mean, std = self.mean_std(attr)
            val = getattr(feat, attr)
            z = abs((val - mean) / std)
            z_scores[attr] = float(z)
            total += z ** 2

        return float(np.sqrt(total / len(attrs))), z_scores


class AnomalyDetector:
    """
    异常声音检测器

    用法:
        detector = AnomalyDetector()
        detector.warmup(audio_8ch)        # 提供一段正常环境音 (3-5s)
        events = detector.process(audio_8ch)  # 检测
    """

    def __init__(self, fs: int = 16000,
                 frame_ms: int = 200, hop_ms: int = 100,
                 threshold: float = 4.0,
                 min_event_duration: float = 0.3):

        self.fs = fs
        self.frame_len = int(fs * frame_ms / 1000)
        self.hop_len = int(fs * hop_ms / 1000)
        self.threshold = threshold
        self.min_event_duration = min_event_duration

        self.extractor = FeatureExtractor(fs=fs)
        self.baseline = BaselineModel(window=30)  # 30帧=3秒基线
        self.prev_feat = None

    def warmup(self, audio_8ch: np.ndarray):
        """用环境噪声建立基线 (取 ch0)"""
        n = (len(audio_8ch) - self.frame_len) // self.hop_len
        for i in range(n):
            start = i * self.hop_len
            frame = audio_8ch[start:start + self.frame_len, 0]
            feat = self.extractor.extract(frame)
            self.baseline.update(feat)

    def _classify(self, feat: AudioFeatures, z_scores: dict) -> EventType:
        """基于声学特征分类事件类型"""
        c = feat.spectral_centroid
        bw = feat.bandwidth

        # HISS: 极高频率, 高过零率
        if feat.high_ratio > 0.8 and c > 3500 and feat.zcr > 0.3:
            return EventType.HISS

        # IMPACT: 中低频窄带, 能量骤升
        if c < 1000 and bw < 200 and feat.energy > 500:
            return EventType.IMPACT

        # ALARM: 中高频窄带, 低过零率
        if 1500 < c < 4000 and bw < 1200 and feat.zcr < 0.2:
            return EventType.ALARM

        # RUMBLE: 低频为主
        if c < 500 and bw < 500 and feat.low_ratio > 0.5:
            return EventType.RUMBLE

        # SPEECH: 中频主导
        if (0.25 < feat.mid_ratio < 0.65 and feat.zcr < 0.2
                and feat.spectral_centroid < 2000 and feat.energy > 100):
            return EventType.SPEECH

        # CLICK: 极短 (<0.3s 检测器外部判断)
        if c < 3000 and bw > 1000 and feat.onset_strength > 2:
            return EventType.CLICK

        return EventType.UNKNOWN

    def process(self, audio_8ch: np.ndarray,
                doa_estimator=None) -> List[Event]:
        """
        处理音频, 返回异常事件列表
        """
        ch = 0  # 用 ch0
        events = []
        active_event = None
        max_score_in_event = 0.0
        best_feat_in_event = None  # 存事件中能量最高的帧特征
        n_frames = (len(audio_8ch) - self.frame_len) // self.hop_len

        for i in range(n_frames):
            start = i * self.hop_len
            frame = audio_8ch[start:start + self.frame_len, ch].astype(np.float64)
            ts = start / self.fs

            feat = self.extractor.extract(frame)
            if self.prev_feat:
                feat.onset_strength = abs(feat.energy - self.prev_feat.energy) / (
                    self.prev_feat.energy + 1e-8)
            self.prev_feat = feat

            # 基线预热完成后才检测
            if not self.baseline.is_warm:
                self.baseline.update(feat)
                continue

            score, z_scores = self.baseline.anomaly_score(feat)

            if score > self.threshold and feat.energy > 1:
                # 异常帧
                max_score_in_event = max(max_score_in_event, score)
                if best_feat_in_event is None or feat.energy > best_feat_in_event.energy:
                    best_feat_in_event = feat

                if active_event is None:
                    # 延迟分类: 等事件结束时用能量最高的帧分类
                    angle = None
                    if doa_estimator:
                        try:
                            result = doa_estimator.estimate(
                                audio_8ch[start:start + self.frame_len])
                            angle = result['angle']
                        except Exception:
                            pass
                    active_event = Event(
                        type=EventType.UNKNOWN, start_time=ts, end_time=ts,
                        confidence=min(score / 8, 1.0),
                        peak_anomaly_score=score, angle=angle,
                    )
                else:
                    active_event.end_time = ts
                    active_event.confidence = max(active_event.confidence,
                                                   min(score / 8, 1.0))
            else:
                # 正常帧 — 加入基线 (更新环境)
                self.baseline.update(feat)

                # 结束事件
                if active_event is not None:
                    dur = active_event.end_time - active_event.start_time
                    if dur >= self.min_event_duration:
                        # 用最佳帧重新分类
                        if best_feat_in_event:
                            active_event.type = self._classify(
                                best_feat_in_event, z_scores)
                        active_event.peak_anomaly_score = max_score_in_event
                        events.append(active_event)
                    active_event = None
                    max_score_in_event = 0.0
                    best_feat_in_event = None

        # 收尾
        if active_event is not None:
            dur = active_event.end_time - active_event.start_time
            if dur >= self.min_event_duration:
                if best_feat_in_event:
                    active_event.type = self._classify(
                        best_feat_in_event, z_scores)
                active_event.peak_anomaly_score = max_score_in_event
                events.append(active_event)

        return events
