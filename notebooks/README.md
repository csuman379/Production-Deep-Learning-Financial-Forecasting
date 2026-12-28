# Colab / Kaggle Thin Launcher

Keep **all reusable code in Git**, not inside giant notebooks. Use a 5-cell launcher like this on free T4/P100 GPUs (never overwrite the platform's pre-installed CUDA `torch`!).

```python
# Cell 1: Check GPU and bf16 vs fp16 support (T4/P100 -> fp16)
import torch
print("CUDA:", torch.cuda.is_available(), "bf16:", torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)
if torch.cuda.is_available():
    print("Device:", torch.cuda.get_device_name(0))

# Cell 2: Clone pinned commit (replace URL and SHA)
!git clone https://github.com/<you>/fin-ts-forecasting.git
%cd fin-ts-forecasting
# !git checkout <PINNED_SHA>

# Cell 3: Install lightweight extras WITHOUT replacing Colab/Kaggle CUDA torch
!pip install -q -e ".[data,lgbm,tracking]"

# Cell 4: Mount durable storage (Colab Drive example) for resumeable checkpoints
# from google.colab import drive; drive.mount('/content/drive')
# CKPT_DIR = "/content/drive/MyDrive/fin_ts_artifacts"

# Cell 5: Pull data, build features, run baselines + TCN (resumeable via --resume-from)
!python scripts/download_data.py --config configs/base.yaml
!python scripts/build_features.py --config configs/base.yaml
!python scripts/train.py --config configs/base.yaml --model lgbm
!python scripts/train.py --config configs/base.yaml --model tcn
!python scripts/evaluate.py --config configs/base.yaml --models zero ridge lgbm tcn
```

**Kaggle tip:** Prefer Kaggle **"Save & Run All"** for full multi-fold runs — it continues executing in the background even if your browser disconnects, and persists `/kaggle/working` outputs cleanly.
