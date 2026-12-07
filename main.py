import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from env import AttrDict
from models.model import MPNet
from dataset import mag_pha_stft, mag_pha_istft


ROOT = Path(__file__).resolve().parent

INPUT_DIR = ROOT / "input"
OUTPUT_DIR = ROOT / "output"
WEIGHT_PATH = ROOT / "weights/best_model.pt"
CONFIG_PATH = ROOT / "weights/config.json"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def load_model():

    with open(CONFIG_PATH, encoding="utf-8") as f:
        h = AttrDict(json.load(f))

    model = MPNet(h).to(device)

    checkpoint = torch.load(
        WEIGHT_PATH,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint["generator"])
    model.eval()

    return model, h


@torch.inference_mode()
def denoise(model, h, noisy):

    wave = torch.from_numpy(noisy).unsqueeze(0).to(device)

    norm = torch.rsqrt(
        wave.square().mean(dim=-1, keepdim=True)
        .clamp_min(1e-8)
    )

    normalized = wave * norm

    mag, pha, _ = mag_pha_stft(
        normalized,
        h.n_fft,
        h.hop_size,
        h.win_size,
        h.compress_factor
    )

    mag_g, pha_g, _ = model(mag, pha)

    restored = mag_pha_istft(
        mag_g,
        pha_g,
        h.n_fft,
        h.hop_size,
        h.win_size,
        h.compress_factor
    )

    restored = restored / norm

    result = restored.squeeze(0).cpu().numpy()

    if len(result) < len(noisy):
        result = np.pad(
            result,
            (0, len(noisy) - len(result))
        )

    result = result[:len(noisy)]

    if not np.isfinite(result).all():
        raise ValueError("Invalid output samples")

    return np.clip(result, -1, 1)


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(
        p for p in INPUT_DIR.iterdir()
        if p.is_file() and p.suffix.lower() == ".wav"
    )

    if not files:
        raise ValueError("input 폴더에 WAV 파일이 없습니다.")

    input_names = {p.name for p in files}

    extra_files = [
        p.name for p in OUTPUT_DIR.iterdir()
        if p.is_file()
        and p.suffix.lower() == ".wav"
        and p.name not in input_names
    ]

    if extra_files:
        raise ValueError("output 폴더에 불필요한 WAV가 있습니다.")

    model, h = load_model()

    print("Device:", device)
    print("Total files:", len(files))

    for index, path in enumerate(files, start=1):

        noisy, sr = sf.read(path, dtype="float32")

        if sr != 16000 or noisy.shape != (48000,):
            raise ValueError(f"Invalid WAV format: {path.name}")

        restored = denoise(model, h, noisy)

        sf.write(
            OUTPUT_DIR / path.name,
            restored,
            sr,
            subtype="PCM_16"
        )

        print(f"[{index}/{len(files)}] {path.name}")

    print("Noise reduction completed.")


if __name__ == "__main__":
    main()