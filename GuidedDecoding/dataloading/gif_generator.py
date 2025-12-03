import zipfile
from PIL import Image
import os

def create_gif_from_zip(output_gif_path, duration, train_imgs, test_imgs):
    # Temporary folder to extract images
    # temp_dir = "temp_images/data"
    # os.makedirs(temp_dir, exist_ok=True)

    # Extract images from the zip file
    # with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    #     zip_ref.extractall(temp_dir)

    # Load images into a list
    
    # image_files = [os.path.join(temp_dir, str(x)+'.png') for x in sorted([int(f.split('.')[0]) for f in os.listdir(temp_dir) if f.endswith(('.png'))])]
    # image_files1 = [os.path.join(temp_dir, str(x)+'.jpg') for x in sorted([int(f.split('.')[0]) for f in os.listdir(temp_dir) if f.endswith(('.jpg'))])]
    # images = [Image.open(img_file) for img_file in image_files]
    # images1 = [Image.open(img_file) for img_file in image_files1]

    images = train_imgs
    images1 = test_imgs

    # Save as GIF

    if images:
        images[0].save(output_gif_path+'.gif', save_all=True, append_images=images[1:], duration=duration, loop=0)
    if images1:
        images1[0].save(output_gif_path+'22.gif', save_all=True, append_images=images1[1:], duration=duration, loop=0)
    
    # Cleanup temporary files
    # for img_file in image_files:
    #     os.remove(img_file)
    # os.rmdir(temp_dir)

# Example usage:
# create_gif_from_zip('output1', 100, "temp_images/data/nyu2_train/basement_0001a_out")
# create_gif_from_zip('output3', 100, "temp_images/data/nyu2_train/furniture_store_0001a_out")
# create_gif_from_zip('output2', 100, "temp_images/data/nyu2_train/bedroom_0050_out")
# create_gif_from_zip('output4', 100, "temp_images/data/nyu2_train/living_room_0019_out")