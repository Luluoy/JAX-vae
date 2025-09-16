import cv2
import os

from jax.lax import outfeed_p

if __name__ == "__main__":
    origin_path = "/home/iopen/code/dataset/pokemon_80"
    output_path = "/home/iopen/code/dataset/pokemon_64"
    img_paths    = [os.path.join(origin_path, img_name) for img_name in os.listdir(origin_path)]
    output_paths = [os.path.join(output_path, img_name) for img_name in os.listdir(origin_path)]

    os.makedirs(output_path, exist_ok=True)

    for img, output in zip(img_paths, output_paths):
        img_source = cv2.resize(cv2.imread(img), (64, 64))
        # cv2.imshow("test", img_source)
        # if cv2.waitKey(0) == ord('q'):
        #     break
        print(output)
        cv2.imwrite(output, cv2.resize(img_source, (64, 64)))