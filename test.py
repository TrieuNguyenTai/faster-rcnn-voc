# import numpy as np
# import torch
# import cv2
# from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn, FasterRCNN_MobileNet_V3_Large_320_FPN_Weights
# from torchvision.models.detection.faster_rcnn import FasterRCNN
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# img = cv2.imread("download.jpg")
# img = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
# img = np.transpose(img,(2,0,1))/255
# img = [torch.from_numpy(img).float()]
# model = fasterrcnn_mobilenet_v3_large_320_fpn(weights=FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT)
# model.eval()
# with torch.no_grad():
#     output = model(img)
#     print(output)

import numpy as np
import torch
import cv2
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

CATEGORIES = ['background', 'aeroplane', 'bicycle', 'bird', 'boat', 'bottle',
              'bus', 'car', 'cat', 'chair', 'cow', 'diningtable', 'dog',
              'horse', 'motorbike', 'person', 'pottedplant', 'sheep', 'sofa',
              'train', 'tvmonitor']

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load model đã train
checkpoint = torch.load('trained_model/last.pt', map_location=device)
model = fasterrcnn_mobilenet_v3_large_320_fpn()
in_channel = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = FastRCNNPredictor(in_channels=in_channel, num_classes=len(CATEGORIES))
model.load_state_dict(checkpoint['model'])
model.eval().to(device)

# Test ảnh — thay tên ảnh tùy ý
img_path = 'bus.jpg'
frame = cv2.imread(img_path)
img = torch.from_numpy(
    np.transpose(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (2,0,1)) / 255.0
).float()

with torch.no_grad():
    output = model([img.to(device)])[0]

for bbox, label, score in zip(output['boxes'], output['labels'], output['scores']):
    if score > 0.3:
        x1, y1, x2, y2 = map(int, bbox)
        cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
        cv2.putText(frame, f'{CATEGORIES[label]} {score:.2f}', (x1,y1-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
        print(f'{CATEGORIES[label]} | score: {score:.2f} | box: {x1},{y1},{x2},{y2}')

cv2.imshow('Result', frame)
cv2.waitKey(0)
cv2.destroyAllWindows()