from yolov5.train import run

if __name__ == '__main__':
    run(
        weights='yolov5s.pt',
        data='/Users/yashsingh/Desktop/RailKavach2/data.yaml',
        epochs=20,
        batch_size=16,
        imgsz=640,
        project='runs/train',
        name='RailKavachModel',
        exist_ok=True,
        device='cpu'
    )
