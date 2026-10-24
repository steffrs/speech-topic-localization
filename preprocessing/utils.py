import torchaudio


def load_audio_mono(path: str, target_sr: int = 16000):
    """Load and resample to mono audio wave of shape [1, L]"""
    wav, sr = torchaudio.load(path, backend="soundfile")
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)  # mono
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    return wav
