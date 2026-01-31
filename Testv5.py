import sys
sys.path.append('./yolov5')  

import torch
from tkinter import Tk, filedialog
import cv2

import numpy as np


model = torch.hub.load('ultralytics/yolov5', 'custom',
                      path='runs/train/RailKavachModel/weights/best.pt',
                      force_reload=False)


model.conf = 0.25


Tk().withdraw()
image_path = filedialog.askopenfilename(title="Select an image", filetypes=[("Image files", "*.jpg *.jpeg *.png")])

if not image_path:
    print("No file selected.")
    exit()


results = model(image_path)


print(results.pandas().xyxy[0])


results.render()


for img in results.ims:
    img_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    cv2.imshow('YOLOv5 Detection', img_bgr)
    cv2.waitKey(0)  # Wait for a key press to close
    cv2.destroyAllWindows()
