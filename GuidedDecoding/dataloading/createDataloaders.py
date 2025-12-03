import argparse
from dataset import NYUDataset
import os
import random
import re
from torch.utils.data import DataLoader
from pathlib import Path
import configparser
import pathlib
import pdb


class CreateDataloader():
    def __init__(self, image_dir='../model/data/nyu_data', num_clients=3, rooms_per=3, batch_size=32):
        self.image_dir = image_dir
        self.parent_dir = os.path.join(self.image_dir, "data", "nyu2_train")
        self.rooms_per = rooms_per
        self.num_clients = num_clients
        config = configparser.ConfigParser()
        config_path = pathlib.Path(__file__).parent.absolute() / "config.cfg"
        config.read(config_path)
        self.room_types = {key: int(value) for key, value in config['ROOMS'].items()}
        self.data_base = config['PATHS']['data_base']

        self.dataset_dirs = []
        self.rooms = []
        self.load_rooms()

        self.data_loaders = []

        for i in range(num_clients):
            loader_list = []
            for j in range(rooms_per):
                train_dataset = NYUDataset(self.data_base, self.dataset_dirs[i][j], self.rooms[i][j], i, val=False, split=True)
                val_dataset = NYUDataset(self.data_base, self.dataset_dirs[i][j], self.rooms[i][j], i, val=True, split=True)

                train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
                val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=True)

                loader_list.append([train_loader,val_loader])
            self.data_loaders.append(loader_list)


    def load_rooms(self):
        for client_idx in range(self.num_clients):
            rooms = self.select_random_rooms()
            dirs_list = []
            for room in rooms:
                pattern = rf'^{room}_\d+.*$'
                print(os.path.abspath(self.parent_dir))
                all_dirs = [d for d in os.listdir(self.parent_dir) if os.path.isdir(os.path.join(self.parent_dir, d)) and re.match(pattern, d)]
                dirs_list.append(os.path.join(self.parent_dir, random.choice(all_dirs)))
                for parent in reversed(Path(os.path.join(self.data_base, "h5s", f"{client_idx}", f"{room}", "val.h5")).parents):
                    parent.mkdir(mode=0o770, exist_ok=True) 
            self.dataset_dirs.append(dirs_list)
            self.rooms.append(rooms)
    
    def select_random_rooms(self):
        return random.sample(list(self.room_types.keys()), self.rooms_per)
    
    def get_loaders(self):
        return self.data_loaders

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Specify the number of clients.")
    parser.add_argument("--num_clients", type=int, default=5)
    parser.add_argument("--image_dir", type=str, default="../../data/nyu_data")
    parser.add_argument("--rooms_per", type=int, default=3)
    args = parser.parse_args()
    
    data_loaders = CreateDataloader(args.image_dir, args.num_clients, args.rooms_per).get_loaders()

    print(data_loaders)

    for batch_idx, (images, depth) in enumerate(data_loaders[0][0][0]):
        if(batch_idx+1 > 5):
            break
        print(f"Batch {batch_idx + 1}:")
        print(f"Image batch shape: {images.shape}")
        print(f"Depth batch shape: {depth.shape}")