import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
from dataset import VOCDataset
import torch
from torch.utils.data import DataLoader
from torchvision.transforms import ToTensor,RandomAffine,ColorJitter, Compose
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn, FasterRCNN_MobileNet_V3_Large_320_FPN_Weights
from pprint import pprint
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from tqdm.autonotebook import tqdm
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import cv2
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
categories = ['background', 'aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat', 'chair',
                        'cow', 'diningtable', 'dog', 'horse', 'motorbike', 'person', 'pottedplant', 'sheep', 'sofa',
                        'train', 'tvmonitor']
model = fasterrcnn_mobilenet_v3_large_320_fpn()
in_channel = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = FastRCNNPredictor(in_channels=in_channel,num_classes=21)
checkpoint = torch.load("trained_model/last.pt",map_location="cpu")
model.load_state_dict(checkpoint["model"])
model = model.float()
cap = cv2.VideoCapture("dog2.mp4")
while cap.isOpened():
    flag, frame = cap.read()
    if not flag:
        break
    img = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    img = np.transpose(img,(2,0,1))/255
    img = [torch.from_numpy(img).float()]
    model.eval()
    with torch.no_grad():
        output = model(img)[0]
        bboxes = output["boxes"]
        labels = output["labels"]
        scores = output["scores"]
        for bbox,label,score in zip(bboxes,labels,scores):
            if score > 0.3:
                x_min,y_min,x_max,y_max = bbox
                cv2.rectangle(frame,(int(x_min),int(y_min)), (int(x_max),int(y_max)), (0,255,0),3)
                category = categories[label]
                cv2.putText(frame,category,(int(x_min),int(y_min)), cv2.FONT_HERSHEY_COMPLEX,3,(0,0,255),2,cv2.LINE_AA)
        re_frame = cv2.resize(frame,(480,720))
        cv2.imshow("Result",re_frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break
cap.release()
cv2.destroyAllWindows()

        
# python -m tensorboard.main --logdir tensorboard