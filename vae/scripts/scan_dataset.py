# from pathlib import PATH
import cv2
import shutil
import os

from numpy import shape 

if __name__ == "__main__":
    dataset_path = "/home/iopen/code/dataset/pokemon"
    img_names = os.listdir(dataset_path)
    
    shape_set = []
    for img_name in img_names:

        img_path = os.path.join(dataset_path, img_name)
        img = cv2.imread(img_path)

        if img.shape not in shape_set:
            shape_set.append(img.shape)
        cv2.imshow("test", img)
        if cv2.waitKey(1) == ord('q'):
            break
    print(shape_set)
    print(len(img_names))