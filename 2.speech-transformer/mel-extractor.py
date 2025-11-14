"""
Fbank:将语音频谱通过mel尺度的三角滤波器组，输出每个滤波器的能量均值
Mel谱图:在 FBank 基础上，对每个滤波器的能量进行对数压缩（log(1+能量)）
计算步骤：
对音频进行短时傅里叶变换(STFT)，得到功率谱
mel滤波器加权，得到FBank
对数压缩得到Mel谱图
DCT降维，CMN，得到MFCC(降维去相关)
"""

import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt


def extract_mel_spectrogram(
    audio_path, sr=16000, n_mels=128, n_fft=2048, hop_length=16, win_length=2048
):
    """
    采样率：每秒采集多少点
    n_mels：mel滤波器个数，将频谱压缩到多少个mel频带
    n_fft：短时傅里叶变换的采样点大小
    hop_length：帧移，窗口每次往后移动的采样点数
    win_length：窗口大小，每帧的长度
    频率上的分辨率越高，时域上的分辨率就越低
    """
    y, sr = librosa.load(audio_path, sr=sr)
    mel_spectrogram = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
    )

    # 转换为对数域的分贝值
    log_mel_spectrogram = librosa.power_to_db(mel_spectrogram, ref=np.max)
    return log_mel_spectrogram


def extract_fbank(
    audio_path, sr=16000, n_mels=128, n_fft=2048, hop_length=16, win_length=2048
):
    y, sr = librosa.load(audio_path, sr=sr)

    # Mel 滤波器组：能量谱
    mel_spectrogram = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        n_mels=n_mels,
        power=1.0,  # !!! VERY IMPORTANT: power=1 → 使用幅度谱，不是功率谱
    )

    # 取 log 得到 Log-FBank
    log_fbank = np.log(np.maximum(mel_spectrogram, 1e-10))

    return log_fbank


audio_path = "/data4/lijiawei/learning/speech_data/201_1_1.wav"
mel_spec = extract_mel_spectrogram(audio_path)
fbank = extract_fbank(audio_path)
plt.figure(figsize=(10, 4))
librosa.display.specshow(mel_spec, x_axis="time", y_axis="mel")
plt.colorbar(format="%+2.0f dB")
plt.title("Mel Spectrogram")
plt.tight_layout()
plt.savefig("mel_features.png", dpi=150, bbox_inches="tight")

plt.figure(figsize=(10, 4))
librosa.display.specshow(fbank, x_axis="time")
plt.colorbar()
plt.title("FBank Features")
plt.tight_layout()
plt.savefig("fbank_features.png", dpi=150, bbox_inches="tight")
