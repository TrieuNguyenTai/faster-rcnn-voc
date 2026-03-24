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
from torchmetrics.detection.mean_ap import MeanAveragePrecision
import os

def collate_fn(batch):
    images,labels = zip(*batch)
    return list(images),list(labels)
def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_transform = Compose(
        [ToTensor(),
         RandomAffine(
            degrees=(-5,5),
            translate=(0.15,0.15),
            scale=(0.85,1.15),
            shear=10
        ),
        ColorJitter(
            brightness=0.125,
            contrast=0.5,
            saturation=0.5,
            hue=0.05
        )]
    )
    train_dataset = VOCDataset(root="./data",year = "2012",image_set = "train",download = False,transform = train_transform)
    val_dataset = VOCDataset(root="./data",year = "2012",image_set = "val",download = False,transform = ToTensor())
    train_dataloader = DataLoader(
        dataset = train_dataset,
        batch_size = 16,
        shuffle=True,
        num_workers=4,
        collate_fn=collate_fn
    )
    val_dataloader = DataLoader(
        dataset = val_dataset,
        batch_size = 4,
        shuffle=True,
        num_workers=4,
        collate_fn=collate_fn
    )
    
    model = fasterrcnn_mobilenet_v3_large_320_fpn(weights=FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,trainable_backbone_layers=3)
    in_channel = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_channels=in_channel,num_classes=len(train_dataset.categories))
    optimizer = torch.optim.SGD(params = model.parameters(),lr=1e-3, momentum =0.9)
    model.to(device)
    writer = SummaryWriter("tensorboard")
    num_iters_per_epoch = len(train_dataloader)
    for epoch in range(10):
        model.train()
        progress_bar = tqdm(train_dataloader,colour="green")
        train_loss = []
        for iter, (images,labels) in enumerate(progress_bar):
            images = [image.to(device) for image in (images)]
            labels = [{"boxes": target["boxes"].to(device),"labels": target["labels"].to(device) } for target in labels] 
            losses = model(images,labels)
            final_loss = sum([loss for loss in losses.values()])
            optimizer.zero_grad()
            final_loss.backward()
            optimizer.step()
            train_loss.append(final_loss.item())
            mean_loss = np.mean(train_loss)
            progress_bar.set_description(
                "Epoch {}/{}. Loss {:0.3f} ".format(epoch,10,mean_loss)
            )
            writer.add_scalar("Train/Loss", mean_loss, epoch*num_iters_per_epoch + iter)
        model.eval()
        progress_bar = tqdm(val_dataloader,colour="yellow")
        metric = MeanAveragePrecision(iou_type="bbox")
        for iter, (images,labels) in enumerate(progress_bar):
            images = [image.to(device) for image in (images)]
            with torch.no_grad():
                outputs = model(images)
            preds = []
            for output in outputs:
                preds.append({
                    "boxes": output["boxes"].to("cpu"),
                    "scores": output["scores"].to("cpu"),
                    "labels":output["labels"].to("cpu")
                })
            targets = []
            for label in labels:
                targets.append({
                    "boxes": label["boxes"],
                    "labels": label["labels"]
                })
            metric.update(preds,targets)
        result = metric.compute()
        pprint(result)
        writer.add_scalar("Val/MAP",result["map"],epoch)
        writer.add_scalar("Val/mAP50",result["map_50"],epoch)
        writer.add_scalar("Val/mAP75",result["map_75"],epoch)
        checkpoint = {
            "model" :model.state_dict(),
            "map":result["map"],
            "epoch":epoch + 1,
            "optimizer_state_dict":optimizer.state_dict()
        }
        torch.save(checkpoint,os.path.join("trained_model","last.pt"))

if __name__ == '__main__':
    train()