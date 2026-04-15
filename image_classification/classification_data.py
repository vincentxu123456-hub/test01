import os

import pandas as pd
from torch.utils.data import Dataset, random_split
from torchvision import transforms as T
from common.utils import *
from image_classification.classification_config import *
from PIL import Image

class ClassificationDataset(Dataset):
    def __init__(self,main_dir,label_path,transform=None):
        self.main_dir = main_dir
        self.transform = transform
        self.all_images = sorted_alphanum(os.listdir(main_dir))
        label_data = pd.read_csv(label_path)
        self.label_data = label_data['target'].tolist()
    def __len__(self):
        return len(self.all_images)
    def __getitem__(self, idx):
        image_path = os.path.join(self.main_dir, self.all_images[idx])
        image = Image.open(image_path).convert('RGB')
        if self.transform is not None:
            image = self.transform(image)
        else:
            raise ValueError('transform must be defined')
        image_label = self.label_data[idx]
        return image, image_label
def create_datasets():
    transform = T.Compose([
        T.Resize((IMG_H, IMG_W)),
        T.ToTensor(),
    ])
    dataset = ClassificationDataset(main_dir=MAIN_DIR, label_path=LABEL_PATH, transform=transform)

    train_dataset,test_dataset = random_split(dataset,[TRAIN_RATIO,TEST_RATIO])
    return train_dataset,test_dataset

if __name__ == '__main__':
    train_dataset,test_dataset = create_datasets()
    print(len(train_dataset),len(test_dataset))