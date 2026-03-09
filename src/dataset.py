# from datasets import load_dataset
# import torch
# import numpy as np
# from torch.utils.data import Dataset

# class FERDataset(Dataset):
#     def __init__(self, split="train"):
#         self.dataset = load_dataset(
#             "abhilash88/fer2013-enhanced",
#             split=split
#         )

#     def __len__(self):
#         return len(self.dataset)

#     def __getitem__(self, idx):
#         sample = self.dataset[idx]

#         # image
#         image = np.array(sample["image"], dtype=np.float32) / 255.0
#         image = torch.tensor(image).unsqueeze(0)  # [1, 48, 48]

#         # label
#         label = torch.tensor(sample["emotion"], dtype=torch.long)

#         return image, label

from datasets import load_dataset
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import numpy as np

class FERDataset(Dataset):
    def __init__(self, split="train"):
        self.dataset = load_dataset(
            "abhilash88/fer2013-enhanced",
            split=split
        )

        # 🔹 Data augmentation ONLY for training
        if split == "train":
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(10),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.ToTensor()
            ])
        else:
            # 🔹 Validation / Test: NO augmentation
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.ToTensor()
            ])

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        sample = self.dataset[idx]

        image = np.array(sample["image"], dtype=np.uint8)
        image = self.transform(image)      # [1, 48, 48]
        label = torch.tensor(sample["emotion"], dtype=torch.long)

        return image, label
