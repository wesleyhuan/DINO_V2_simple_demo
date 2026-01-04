# VIT_DINO 範例

簡易示範如何使用 DINOv2 的 ViT 模型來從影像擷取特徵向量（feature vector）。

**專案描述**
- 使用 `torch.hub` 載入 `facebookresearch/dinov2` 的 `dinov2_vitb14` 模型。
- 範例會載入一張圖片，對其做預處理，送入模型並輸出特徵向量的形狀與前幾個值。

**需求 (Requirements)**
- Python 3.8+
- 參考套件請見 [requirements.txt](requirements.txt#L1-L10)。

**安裝**
1. 建議建立虛擬環境：

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**使用方法 (Usage)**
- 直接執行主程式：

```bash
python main.py
```

- 執行後程式會：
  - 若 `sample_data/dog.jpg` 不存在，會由 `sample_image.py` 下載範例圖。
  - 對圖片做 Resize / CenterCrop / Normalize，並送入 DINOv2 模型。
  - 印出特徵向量的形狀 (例如 `torch.Size([1, 384])`) 以及前 5 個特徵值。

**檔案說明**
- `main.py`：主程式，載入模型並提取範例圖像特徵。
- `sample_image.py`：下載並準備範例圖像到 `sample_data/`。
- `requirements.txt`：相依套件清單。
- `sample_data/`：存放下載的範例圖像（執行時會自動建立）。

**注意事項**
- 若系統有 GPU 並安裝對應 CUDA 版本的 `torch`，程式會自動使用 GPU 加速。
- 第一次執行會從網路下載模型與範例圖像，請確保網路連線。

**授權 (License)**
- 此專案未指定明確授權，請依需求自行加入授權條款。

---

本專案為基本介紹DINO_V2的使用介紹