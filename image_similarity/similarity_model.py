import torch
import torch.nn as nn



# 分别定义编码器跟解码器
# 1 编码器
class ConvEncoder(nn.Module):
    def __init__(self):
        super(ConvEncoder,self).__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=5, stride=1, padding=2)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=5, stride=1, padding=2)
        self.conv3 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=5, stride=1, padding=2)
        self.conv4 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=5, stride=1, padding=2)
        self.conv5 = nn.Conv2d(in_channels=128, out_channels=256, kernel_size=5, stride=1, padding=2)
        self.conv6 = nn.Conv2d(in_channels=256, out_channels=512, kernel_size=5, stride=1, padding=2)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
    def forward(self,x):
        x = torch.relu(self.conv1(x))
        x = self.pool(x)
        x = torch.relu(self.conv2(x))
        x = self.pool(x)
        x = torch.relu(self.conv3(x))
        x = self.pool(x)
        x = torch.relu(self.conv4(x))
        x = self.pool(x)
        x = torch.relu(self.conv5(x))
        x = self.pool(x)
        x = torch.relu(self.conv6(x))
        x = self.pool(x)
        x = x.squeeze(-1).squeeze(-1) # 降维处理
        return x

class ConvDecoder(nn.Module):
    def __init__(self):
        super(ConvDecoder,self).__init__()
        self.conv_t1 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.conv_t2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.conv_t3 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv_t4 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.conv_t5 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.conv_t6 = nn.ConvTranspose2d(16, 3, kernel_size=2, stride=2)
    def forward(self,x):
        x = x.unsqueeze(-1).unsqueeze(-1)
        x = torch.relu(self.conv_t1(x))
        x = torch.relu(self.conv_t2(x))
        x = torch.relu(self.conv_t3(x))
        x = torch.relu(self.conv_t4(x))
        x = torch.relu(self.conv_t5(x))
        x = torch.sigmoid(self.conv_t6(x))
        return x

if __name__ == '__main__':
    decoder = ConvDecoder()
    encoder = ConvEncoder()
    input = torch.randn(10, 3, 64, 64)
    embeddings = encoder(input)
    outputs = decoder(embeddings)
    print(embeddings.shape)
    print(outputs.shape)