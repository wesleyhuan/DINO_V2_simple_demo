from torchvision.datasets.utils import download_url
from PIL import Image
import os

def prepare_sample_image():
    # 建立一個資料夾來存放範例圖像
    data_dir = "sample_data"
    os.makedirs(data_dir, exist_ok=True)

    # 下載範例圖像 (例如一張狗的圖片)
    url = "https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg"
    download_url(url, "./sample_data", "dog.jpg")

    # 驗證圖像可以正常載入
    img = Image.open("./sample_data/dog.jpg").convert("RGB")
    print(f"範例圖像大小: {img.size}")