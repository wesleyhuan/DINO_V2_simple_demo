import torch
import torchvision.transforms as T
from PIL import Image
import requests
from io import BytesIO
import matplotlib.pyplot as plt
from sample_image import prepare_sample_image
import os

# 步驟 1: 載入 DINOv2 模型
# 我們使用最小的模型 'dinov2_vitb14' 作為範例
# 其他模型 : 'dinov2_vitb14' (Base), 'dinov2_vitl14' (Large), 'dinov2_vitg14' (Giant)
model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
model.eval() # 設定模型為評估模式

# 確認是否有GPU可用
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用裝置: {device}")
model.to(device)

# 步驟 2: 圖像預處理
# DINOv2 模型需要特定的輸入尺寸和正規化 : 224x224 (或 14 的倍數)，並進行標準化

transform = T.Compose([
    T.Resize(252, interpolation=T.InterpolationMode.BICUBIC), # 調整圖像大小
    T.CenterCrop(224), # 中心裁剪
    T.ToTensor(), # 轉換為tenstor
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) # ImageNet 標準化
])

# 步驟 3: 載入範例圖像
# 如果沒有範例圖像，則下載一張
sample_image_dir = "./sample_data"
image_name = "dog.jpg"

if image_name not in os.listdir(sample_image_dir):
    print("下載範例圖像...")
    prepare_sample_image()  # 從 sample_image.py 下載並顯示範例圖像
img = Image.open(sample_image_dir + "/" + image_name).convert("RGB")

# 轉換圖片並增加batch維度 (1, 3, 224, 224)
input_tensor = transform(img).unsqueeze(0).to(device)

# 步驟 4: 提取圖像特徵
with torch.no_grad():
    # 預設輸出是全域特徵向量 (CLS token)
    features = model(input_tensor)

print(f"特徵向量形狀: {features.shape}") # 預期輸出: torch.Size([1, 384])
print("前 5 個特徵值:", features[0, :5])