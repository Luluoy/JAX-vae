import os
import random
import shutil
from PIL import Image

def split_dataset(
    folder_path: str,
    split_ratio: float = 0.8,
    resize: tuple[int, int] | None = None,
    allow_overlap: bool = False,
    seed: int = 42,
):
    """
    将文件夹中的 png 图片按比例划分为 train / eval。

    Args:
        folder_path (str): 包含 png 图片的文件夹。
        split_ratio (float): train 占比，例如 0.8 表示 80% train, 20% eval。
        resize (tuple[int, int] | None): 如果指定，就会 resize 图片 (W, H)。
        allow_overlap (bool): eval 部分是否允许和 train 重复。
        seed (int): 随机种子，保证可复现。
    """

    random.seed(seed)

    # 1. 获取所有 png 图片
    img_list = [f for f in os.listdir(folder_path) if f.lower().endswith(".png")]
    if not img_list:
        raise ValueError("文件夹中没有 png 图片")

    # 2. 创建 train / eval 子目录
    train_dir = os.path.join(folder_path, "train")
    eval_dir = os.path.join(folder_path, "eval")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(eval_dir, exist_ok=True)

    # 3. 随机划分
    random.shuffle(img_list)
    train_size = int(len(img_list) * split_ratio)
    train_imgs = img_list[:train_size]
    eval_imgs = img_list[train_size:]

    if allow_overlap:
        # eval 随机从所有图中采样，不影响 train
        eval_imgs = random.sample(img_list, len(img_list) - train_size)

    # 4. 移动并可选 resize
    def process_and_move(img_name, target_dir):
        src_path = os.path.join(folder_path, img_name)
        dst_path = os.path.join(target_dir, img_name)

        if resize:
            with Image.open(src_path) as img:
                img_resized = img.resize(resize, Image.LANCZOS)
                img_resized.save(dst_path)
            os.remove(src_path)  # 删除原图
        else:
            shutil.move(src_path, dst_path)

    for img in train_imgs:
        process_and_move(img, train_dir)
    for img in eval_imgs:
        process_and_move(img, eval_dir)

    print(f"处理完成：{len(train_imgs)} 张图像放到 train，{len(eval_imgs)} 张图像放到 eval。")


if __name__ == "__main__":
    # 使用示例
    split_dataset(
        folder_path="/home/iopen/code/dataset/MNIST",  # 替换成你的数据集路径
        split_ratio=0.8,
        # resize=(32, 32),  # 或 None
        allow_overlap=False
    )
