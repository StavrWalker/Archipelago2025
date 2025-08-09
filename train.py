import os
from tqdm import tqdm
from ultralytics import YOLO
from ultralytics.data.split import autosplit

def main():
    dataset_folder = os.getcwd() + "\\datasets\\data\\images"

    model = YOLO("yolo11n.pt")
    model.to('cuda')

    autosplit(dataset_folder, weights=(0.90, 0.10, 0.0))
    
    results = model.train(
        data="data.yaml",
        epochs=8,
        imgsz=1280,
        batch=15,
        device='cuda:0',
        save_period=1,
    )

if __name__ == '__main__':
    main()
