import torch
from torchvision.datasets import VOCDetection
from pprint import pprint
from torchvision.transforms import ToTensor
import numpy as np
import cv2
import matplotlib.pyplot as plt
def image_show(pil_image, ann):   #show anh
    img_rgb = np.array(pil_image)
    img_bgr = cv2.cvtColor(img_rgb,cv2.COLOR_RGB2BGR)
    objects = ann["annotation"]["object"]
    for obj in objects:
        xmin = int(obj["bndbox"]["xmin"])
        ymin = int(obj["bndbox"]["ymin"])
        xmax = int(obj["bndbox"]["xmax"])
        ymax = int(obj["bndbox"]["ymax"])
        cv2.rectangle(img_bgr,(xmin,ymin),(xmax,ymax),(0,255,0),2)
    pil_show = cv2.cvtColor(img_bgr,cv2.COLOR_BGR2RGB)
    plt.figure(figsize=(10,7))
    plt.imshow(pil_show)
    plt.axis("off")
    plt.show()

class VOCDataset(VOCDetection):
    def __init__(self,root,year,image_set,download,transform):
        super().__init__(root,year,image_set,download,transform)
        self.categories = ['background', 'aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat', 'chair',
                        'cow', 'diningtable', 'dog', 'horse', 'motorbike', 'person', 'pottedplant', 'sheep', 'sofa',
                        'train', 'tvmonitor']
    def __getitem__(self, item):
        image,data = super().__getitem__(item)
        all_boxes = []
        all_labels = []
        for obj in data["annotation"]["object"]:
            x_min = int(obj["bndbox"]["xmin"])
            y_min = int(obj["bndbox"]["ymin"])
            x_max = int(obj["bndbox"]["xmax"])
            y_max = int(obj["bndbox"]["ymax"])
            all_boxes.append((x_min,y_min,x_max,y_max))
            all_labels.append(self.categories.index(obj["name"]))
        all_boxes = torch.FloatTensor(all_boxes)
        all_labels = torch.LongTensor(all_labels)
        target = {
            "boxes": all_boxes,
            "labels": all_labels
        }
        return image,target #  target-> boxes, labels

            


if __name__ == '__main__':
    transform = ToTensor()
    dataset = VOCDataset(root="./data",year = "2012",image_set = "trainval",download = False,transform = transform)  
    image,target = dataset.__getitem__(2000)
    print(image.shape)
    print(target)
    


    
