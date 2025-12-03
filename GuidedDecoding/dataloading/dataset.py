import os
from PIL import Image
import h5py
import numpy as np
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split

DATA_BASE = "/Users/aditya/UT_Drive/Fall_24/senior_design/weekly/edgemapper-2025/data/nyu_data/data/"

class NYUDataset(Dataset):
    def __init__(self, data_base, image_dir, room, client_idx, val=False, split=False):
        self.image_dir = image_dir
        if val:
            self.h5_path = os.path.join(data_base, "h5s", f"{client_idx}",  f"{room}", "val.h5")
        else:
            self.h5_path = os.path.join(data_base, "h5s", f"{client_idx}",  f"{room}", "train.h5")
        self.val = val
        self.split = split
        
        self.X_paths = [os.path.join(image_dir, str(x)+'.jpg') for x in sorted([int(f.split('.')[0]) for f in os.listdir(image_dir) if f.endswith(('.jpg'))])]
        self.y_paths = [os.path.join(image_dir, str(x)+'.png') for x in sorted([int(f.split('.')[0]) for f in os.listdir(image_dir) if f.endswith(('.png'))])]
        self.save_as_h5()

        if(split):
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(self.X_data, self.y_data, test_size=0.2, shuffle=False)
            self.X_train_img, self.X_test_img, self.y_train_img, self.y_test_img = train_test_split(self.X_img, self.Y_img, test_size=0.2, shuffle=False)
            # create_gif_from_zip(room, 100, self.X_train_img, self.X_test_img)
        else:
            self.X_train = self.X_data
            self.y_train = self.y_data

    def __len__(self):
        if(self.val):
            return len(self.X_test)
        else:
            return len(self.X_train)

    def __getitem__(self, idx):
        if(self.val):
            return (self.X_test[idx], self.y_test[idx])
        else:
            return (self.X_train[idx], self.y_train[idx])
    
    def save_as_h5(self):
        with h5py.File(self.h5_path, 'w') as h5_file:
            X_data = []
            y_data = []
            self.X_img = []
            self.Y_img = []

            for x_path, y_path in zip(self.X_paths, self.y_paths):
                
                X_img = Image.open(x_path)
                X_array = np.array(X_img)
                self.X_img.append(X_img)
                X_data.append(X_array)

                y_img = Image.open(y_path)
                y_array = np.array(y_img)
                self.Y_img.append(y_img)
                y_data.append(y_array)
            
            X_data = np.array(X_data)
            y_data = np.array(y_data)

            self.X_data = X_data
            self.y_data = y_data

            h5_file.create_dataset('X', data=X_data)
            h5_file.create_dataset('y', data=y_data)
        
        print(f"Dataset saved to {self.h5_path}")