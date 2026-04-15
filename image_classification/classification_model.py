from torch import nn
import torch

class Classifier(nn.Module):
    def __init__(self,num_classes = 5):
        super(Classifier,self).__init__()
        self.model = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=8, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(in_channels=8, out_channels=16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Flatten(),
            nn.Linear(in_features=4096, out_features=num_classes),

        )
    def forward(self, x):
        return self.model(x)

if __name__ == '__main__':
    model = Classifier()
    print(model)
    test_data = torch.randn(1,3,64,64)
    y = model(test_data)
    print(y.shape)