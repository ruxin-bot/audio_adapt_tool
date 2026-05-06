"""
声源定位 (Direction of Arrival)
基于 6 麦环形阵列的声源角度估计

因为是 Jetson 端处理, 不依赖 VTN 固件

方法对比:
  1. SRP-PHAT (相位) — 需要独立麦克风信号, 当前 AC107 配置不满足
  2. 幅度比定位 (能量) — 当前推荐, 利用各通道振幅差异
  3. VTN 串口角度 — 最可靠, 但只在"小飞小飞"唤醒时触发

当前实现: 幅度比 (能量加权质心) 定位
"""

import numpy as np
from typing import List, Optional, Tuple

SOUND_SPEED = 343.0


class AmpRatioDOA:
    """
    幅度比声源定位

    原理:
      6 麦环形阵列各通道接收到的信号能量与声源方向相关。
      声源正对某麦克风时该通道能量最大, 180° 对面的通道最小。
      用能量加权质心 + 方向向量合成估计角度。

    用法:
        doa = AmpRatioDOA()
        result = doa.estimate(audio_8ch)
        print(f"角度: {result['angle']:.1f}°")
    """

    def __init__(self, fs: int = 16000,
                 mic_angles_deg: Optional[List[float]] = None):
        """
        参数:
            mic_angles_deg: 6 通道的阵列安装角度
                            默认 ch0=0°, ch1=60°, ..., ch5=300°
        """
        self.fs = fs
        if mic_angles_deg is None:
            self.mic_angles = np.array([0.0, 60.0, 120.0, 180.0, 240.0, 300.0])
        else:
            self.mic_angles = np.array(mic_angles_deg[:6])

    def estimate(self, audio: np.ndarray,
                 mic_channel_map: Optional[List[int]] = None) -> dict:
        """
        估计声源角度

        参数:
            audio: (N, 8) int16 多通道音频
            mic_channel_map: 6 元列表, 默认 [0,1,2,3,4,5]

        返回:
            {
                'angle': float,          # 估计角度 (0-360°)
                'confidence': float,     # 置信度 (0~1), 基于能量对比度
                'channel_energy': [...], # 各通道能量
                'channel_rms': [...],    # 各通道 RMS
            }
        """
        if mic_channel_map is None:
            mic_channel_map = [0, 1, 2, 3, 4, 5]
        mics = mic_channel_map[:6]

        if audio.ndim != 2 or audio.shape[1] < 6:
            raise ValueError(f"需要至少 6 通道, 实际 shape={audio.shape}")

        # 各通道 RMS
        rms = np.array([np.sqrt(np.mean(audio[:, ch].astype(np.float64) ** 2))
                        for ch in mics])

        # 能量
        energy = rms ** 2
        total_energy = np.sum(energy)

        if total_energy < 1:
            return {
                'angle': 0.0,
                'confidence': 0.0,
                'channel_energy': energy.tolist(),
                'channel_rms': rms.tolist(),
            }

        # 加权质心: 用能量加权计算方向向量
        angles_rad = np.deg2rad(self.mic_angles)
        # 每个通道的能量贡献方向向量
        vec_x = np.sum(energy * np.cos(angles_rad))
        vec_y = np.sum(energy * np.sin(angles_rad))

        # 合成角度
        angle = float(np.rad2deg(np.arctan2(vec_y, vec_x)) % 360)

        # 置信度: 能量分布的方向性强度
        # 归一化到 [0, 1]
        vec_mag = np.sqrt(vec_x ** 2 + vec_y ** 2)
        # 理论最大幅度: 所有能量集中在一个通道
        max_mag = total_energy
        confidence = float(min(vec_mag / max_mag, 1.0))

        # 对比度: (最大能量 - 最小能量) / 总能量
        contrast = float((np.max(energy) - np.min(energy)) / (total_energy + 1e-15))

        return {
            'angle': angle,
            'confidence': confidence,
            'contrast': contrast,
            'channel_energy': (energy / total_energy).tolist(),
            'channel_rms': rms.tolist(),
        }

    def estimate_continuous(self, audio: np.ndarray,
                            mic_channel_map: Optional[List[int]] = None,
                            frame_ms: int = 200, hop_ms: int = 100,
                            min_energy: float = 100.0) -> List[dict]:
        """
        连续帧定位

        返回: [{angle, confidence, time_s, rms}, ...]
        """
        if mic_channel_map is None:
            mic_channel_map = [0, 1, 2, 3, 4, 5]
        mics = mic_channel_map[:6]
        n_total = audio.shape[0]
        frame_len = int(self.fs * frame_ms / 1000)
        hop_len = int(self.fs * hop_ms / 1000)

        results = []
        start = 0
        while start + frame_len <= n_total:
            frame = audio[start:start + frame_len]
            ts = start / self.fs

            # 快速 VAD
            frame_energy = np.sqrt(np.mean(frame[:, mics].astype(np.float64) ** 2))
            if frame_energy < min_energy:
                start += hop_len
                continue

            result = self.estimate(frame, mic_channel_map)
            result['time_s'] = ts
            result['frame_rms'] = float(frame_energy)
            results.append(result)
            start += hop_len

        return results

    @staticmethod
    def estimate_from_rms(rms: np.ndarray,
                          mic_angles_deg: Optional[List[float]] = None) -> dict:
        """
        从已知 RMS 值直接估计角度 (不依赖原始音频)
        用于预处理好的通道数据
        """
        if mic_angles_deg is None:
            angles = np.array([0.0, 60.0, 120.0, 180.0, 240.0, 300.0])
        else:
            angles = np.array(mic_angles_deg[:6])

        rms = np.array(rms, dtype=np.float64)
        energy = rms ** 2
        total = np.sum(energy)

        if total < 1:
            return {'angle': 0.0, 'confidence': 0.0}

        ang_rad = np.deg2rad(angles)
        vec_x = np.sum(energy * np.cos(ang_rad))
        vec_y = np.sum(energy * np.sin(ang_rad))
        angle = float(np.rad2deg(np.arctan2(vec_y, vec_x)) % 360)

        vec_mag = np.sqrt(vec_x ** 2 + vec_y ** 2)
        confidence = float(min(vec_mag / total, 1.0))

        return {'angle': angle, 'confidence': confidence}


def amplitude_to_direction(rms_6ch: np.ndarray) -> float:
    """
    快速工具函数: 从 6 通道 RMS 数组直接返回角度

    >>> amplitude_to_direction(np.array([5, 1, 0, 0, 0, 5]))
    330.0  # 声音在 ch0/ch5 之间
    """
    return AmpRatioDOA.estimate_from_rms(rms_6ch)['angle']
