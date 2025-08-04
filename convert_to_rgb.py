from PIL import Image
import os

def convert_image_to_rgb(image_path):
    try:
        img = Image.open(image_path)
        if img.mode != 'RGB':
            img = img.convert('RGB')
            img.save(image_path)
            print(f"Converted to RGB: {image_path}")
        else:
            print(f"Already RGB: {image_path}")
    except Exception as e:
        print(f"Error converting {image_path}: {e}")

def convert_all_images(folder_path):
    for root, _, files in os.walk(folder_path):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                img_path = os.path.join(root, file)
                convert_image_to_rgb(img_path)

if __name__ == "__main__":
    dataset_folder = "dataset"  # make sure your images are inside this folder
    convert_all_images(dataset_folder)
