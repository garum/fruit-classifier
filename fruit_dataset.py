import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from config import IMAGE_SIZE,TRAIN_PATH,TEST_PATH
from datasets import load_from_disk


class FruitDataset(Dataset):

    def __init__(self, hf_dataset, transform = None):
        self.dataset = hf_dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):

        sample = self.dataset[idx]

        image = sample["image"]
        label = sample["label"]

        # Convert image to RGB
        image = image.convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


def get_transforms():

    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    test_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    return train_transform, test_transform

def get_dataloader():
    train_transform,test_transform =get_transforms()
    train_ds = load_from_disk(TRAIN_PATH)
    test_ds =load_from_disk(TEST_PATH)
    train_dataset = FruitDataset(hf_dataset=train_ds,transform=train_transform)
    test_dataset = FruitDataset(hf_dataset=test_ds,transform=test_transform)
    train_dataloader = DataLoader(train_dataset, batch_size = 32,  shuffle=True, num_workers=0)
    test_dataloader = DataLoader(test_dataset, batch_size = 32,  shuffle=False, num_workers=0)
    return train_dataloader,test_dataloader