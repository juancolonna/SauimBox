import torch
import torchaudio
import torchaudio.functional as F
import matplotlib.pyplot as plt
import numpy as np
import os
from PIL import Image

file_path = 'data_cold_forest_daylight.wav'

n_fft = 2048
hop_length = n_fft // 3
n_filters = 258

patch_size = 256
overlap = 0.5
output_dir = 'spectrogram_patches'


def logfloor_normalization(S, percentile=20, min_db=-3, max_db=45):

    # Convert power to dB
    S_db = 10 * torch.log10(S.clamp(min=1e-10))

    # Estimate noise floor for each frequency band
    floor = torch.quantile(
        S_db,
        percentile / 100.0,
        dim=1,
        keepdim=True
    )

    # Subtract noise floor
    S_logfloor = S_db - floor

    # Normalize to [0, 100]
    S_norm = (
        (S_logfloor - min_db) /
        (max_db - min_db)
    ) * 100

    return torch.clamp(S_norm, 0, 100)

import os
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

def save_spectrogram_patches(S, output_dir, patch_size=256, overlap=0.5, cmap='magma'):
    os.makedirs(output_dir, exist_ok=True)

    stride = int(patch_size * (1 - overlap))

    n_freqs, n_frames = S.shape

    if n_freqs != patch_size:
        raise ValueError(
            f"O espectrograma deve ter {patch_size} bandas "
            f"de frequência. Encontradas: {n_freqs}"
        )

    patch_count = 0

    # Normalizar para o intervalo [0, 1]
    S_norm = (S.clamp(0, 100) / 100).cpu().numpy()

    # Obter o mapa de cores
    color_map = plt.get_cmap(cmap)

    for t in range(0, n_frames - patch_size + 1, stride):

        # Extrair janela
        patch = S_norm[:, t:t + patch_size]

        # Inverter eixo das frequências
        patch = np.flipud(patch)

        # Aplicar mapa de cores e converter para RGB
        patch_rgb = (color_map(patch)[:, :, :3] * 255).astype(np.uint8)

        # Salvar JPG
        img = Image.fromarray(patch_rgb, mode='RGB')

        filename = os.path.join(
            output_dir,
            f'patch_{patch_count:06d}.jpg'
        )

        img.save(filename, quality=95)

        patch_count += 1

    print(f"Saved {patch_count} patches in {output_dir}")

    return patch_count

# Load audio
audio, sample_rate = torchaudio.load(file_path)

if sample_rate != 32000:
    resampler = torchaudio.transforms.Resample(
        orig_freq=sample_rate,
        new_freq=32000
    )
    audio = resampler(audio)
    sample_rate = 32000

# Convert to mono
audio = audio.mean(dim=0)

# 1. Generate STFT
window = torch.hann_window(n_fft)

D = torch.stft(
    audio,
    n_fft=n_fft,
    hop_length=hop_length,
    win_length=n_fft,
    window=window,
    center=True,
    return_complex=True
)

# 2. Power spectrogram
S = D.abs() ** 2

# 3. Generate linear filterbank
fb = F.linear_fbanks(
    n_freqs=n_fft // 2 + 1,
    f_min=0,
    f_max=sample_rate / 2,
    n_filter=n_filters,
    sample_rate=sample_rate
)

# 4. Apply filterbank
S_linear = fb.T @ S
S_linear = S_linear[1:-1, :]

# 5. Log-floor normalization
S_norm = logfloor_normalization(S_linear)

print("Spectrogram shape:", S_norm.shape)

save_spectrogram_patches(
    S_norm,
    output_dir=output_dir,
    patch_size=patch_size,
    overlap=overlap
)

# 6. Frequency and time axes
frequencies = torch.linspace(
    0,
    sample_rate / 2,
    n_filters
)
frequencies = frequencies[1:-1]
print(frequencies)

times = torch.arange(
    S_norm.shape[1]
) * hop_length / sample_rate

# 7. Plot
plt.figure(figsize=(14, 5))

plt.pcolormesh(
    times.numpy(),
    frequencies.numpy(),
    S_norm.numpy(),
    shading='auto',
    cmap='magma',
    vmin=0,
    vmax=100
)

plt.xlabel('Time (s)')
plt.ylabel('Frequency (Hz)')
plt.title(f'Linear Filterbank Spectrogram ({n_filters} bands)')
plt.colorbar(label='Normalized intensity (0-100)')

plt.tight_layout()
plt.show()


