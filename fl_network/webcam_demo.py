import cv2
import threading
import numpy as np
from PIL import Image
import torch
import torchvision
import torchvision.transforms as T

# Use torchvision's DeepLabV3 for image segmentation

def run_realtime_segmentation(model, device='cpu', display_output=True):
    """
    Capture frames from a Logitech webcam,
    run them through the segmentation model, and output segmentation in real time.
    """
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam.")
        return

    preprocess = T.Compose([
        T.ToPILImage(),
        T.Resize((480, 640)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame from webcam.")
                break

            # frame: BGR uint8
            input_tensor = preprocess(frame).unsqueeze(0).to(device)

            with torch.no_grad():
                output = model(input_tensor)["out"]
                seg = torch.argmax(output.squeeze(), dim=0).cpu().numpy()

            # Colorize segmentation
            seg_vis = decode_segmap(seg)

            if display_output:
                cv2.imshow('Webcam', frame)
                cv2.imshow('Segmentation', seg_vis)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()

def decode_segmap(seg):
    # Use Pascal VOC colormap for 21 classes
    label_colors = np.array([
        (0, 0, 0),        # 0=background
        (128, 0, 0),      # 1=aeroplane
        (0, 128, 0),      # 2=bicycle
        (128, 128, 0),    # 3=bird
        (0, 0, 128),      # 4=boat
        (128, 0, 128),    # 5=bottle
        (0, 128, 128),    # 6=bus
        (128, 128, 128),  # 7=car
        (64, 0, 0),       # 8=cat
        (192, 0, 0),      # 9=chair
        (64, 128, 0),     # 10=cow
        (192, 128, 0),    # 11=dining table
        (64, 0, 128),     # 12=dog
        (192, 0, 128),    # 13=horse
        (64, 128, 128),   # 14=motorbike
        (192, 128, 128),  # 15=person
        (0, 64, 0),       # 16=potted plant
        (128, 64, 0),     # 17=sheep
        (0, 192, 0),      # 18=sofa
        (128, 192, 0),    # 19=train
        (0, 64, 128),     # 20=tv/monitor
    ])
    r = np.zeros_like(seg).astype(np.uint8)
    g = np.zeros_like(seg).astype(np.uint8)
    b = np.zeros_like(seg).astype(np.uint8)
    for l in range(0, 21):
        idx = seg == l
        r[idx] = label_colors[l, 0]
        g[idx] = label_colors[l, 1]
        b[idx] = label_colors[l, 2]
    rgb = np.stack([r, g, b], axis=2)
    return rgb

if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = torchvision.models.segmentation.deeplabv3_resnet50(pretrained=True).to(device)
    model.eval()
    run_realtime_segmentation(model, device=device, display_output=True)

    # Keep the main thread alive (replace with your server logic if needed)
    import time
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("Main thread interrupted, exiting...")