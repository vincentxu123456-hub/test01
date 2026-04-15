from torch import nn
import torch

# 自定义神经网络类：基于CNN的去噪器
class ConvDenoiser(nn.Module):
    def __init__(self,):
        super(ConvDenoiser,self).__init__()
        # 编码器
        # 卷积层
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=16, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(in_channels=16, out_channels=8, kernel_size=3, stride=1, padding=1)
        self.conv4 = nn.Conv2d(in_channels=32, out_channels=3, kernel_size=3, stride=1, padding=1)

        # 池化层
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)

        # 转置卷积
        self.conv_t1 = nn.ConvTranspose2d(in_channels=8, out_channels=8, kernel_size=2, stride=2)
        self.conv_t2 = nn.ConvTranspose2d(in_channels=8, out_channels=16, kernel_size=2, stride=2)
        self.conv_t3 = nn.ConvTranspose2d(in_channels=16, out_channels=32, kernel_size=2, stride=2)

    # 前向传播
    def forward(self,x):
        # 编码
        x = torch.relu(self.conv1(x))
        #print('conv1:',x.shape)
        x = self.pool(x)
        #print('pool1:',x.shape)

        x = torch.relu(self.conv2(x))
        #print('conv2:',x.shape)
        x = self.pool(x)
        #print('pool2:',x.shape)

        x = torch.relu(self.conv3(x))
        #print('conv3:',x.shape)
        x = self.pool(x)
       # print('pool3:',x.shape)

        x = torch.relu(self.conv_t1(x))
        #print('conv_t1:',x.shape)

        x = torch.relu(self.conv_t2(x))
        # print('conv_t2:',x.shape)

        x = torch.relu(self.conv_t3(x))
        #print('conv_t3:',x.shape)

        x = torch.relu(self.conv4(x))
        # print('conv4:',x.shape)
        return x

if __name__ == '__main__':
    model = ConvDenoiser()
    x = torch.randn(12, 3, 64, 64)
    out = model(x)
    print(out.shape)