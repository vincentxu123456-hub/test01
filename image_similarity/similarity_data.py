import os
from PIL import Image
import torchvision.transforms as T
from torch.utils.data import Dataset, random_split
from common.utils import sorted_alphanum
from image_similarity.similarity_config import *


class ImageDataset(Dataset):
    def __init__(self, image_dir, transform=None):
        self.image_dir = image_dir
        self.transform = transform
        self.image_names = sorted_alphanum(os.listdir(image_dir))
    def __len__(self):
        return len(self.image_names)
    def __getitem__(self, idx):
        image_path = os.path.join(self.image_dir,self.image_names[idx])
        image = Image.open(image_path).convert('RGB')
        if self.transform is not None:
            img_tensor = self.transform(image)
        else:
            raise ValueError("transform is not defined")
        return img_tensor,img_tensor
def create_datasets():
    transform = T.Compose([
        T.Resize((IMG_H, IMG_W)),
        T.ToTensor(),
    ])
    dataset = ImageDataset(IMG_PATH, transform=transform)
    train_dataset,val_dataset,test_dataset = random_split(dataset,[TRAIN_RATIO, VAL_RATIO, TEST_RATIO])
    return train_dataset,val_dataset,test_dataset


if __name__ == '__main__':
    train_dataset,val_dataset,test_dataset = create_datasets()
    print(len(train_dataset),len(val_dataset),len(test_dataset))
