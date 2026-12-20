from __future__ import print_function
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch import Tensor
from torchvision import datasets, transforms
from torch.optim.lr_scheduler import StepLR
from torch.utils.data.sampler import SubsetRandomSampler
from torchsummary import summary

import random
from tqdm import tqdm

import numpy as np
import pandas as pd

def sigmoid(x: torch.tensor):
    y = 1/(1+torch.exp(-x))
    return y

def sigmoid_2(x: torch.tensor):
    y = 1/(1+torch.exp(-x))*torch.pow(x, 2)
    return y

def sigmoid_3(x: torch.tensor):
    y = 1/(1+torch.exp(-x))*torch.pow(x, 3)
    return y

def tanh(x: torch.tensor):
    y = (1-torch.exp(-x))/(1+torch.exp(-x))
    return y

def tanh_2(x: torch.tensor):
    y = (1-torch.exp(-x))/(1+torch.exp(-x))*0.5*torch.pow(x, 2)
    return y

def tanh_3(x: torch.tensor):
    y = (1-torch.exp(-x))/(1+torch.exp(-x))*0.5*torch.pow(x, 3)
    return y

class Sigmoid2(nn.Module):
    def forward(self, input: Tensor) -> Tensor:
        return sigmoid_2(input)
    
# nn.ReLU() = nn.ReLU()
# nn.ReLU() = nn.Sigmoid()
criterion = nn.CrossEntropyLoss()

# # VGG16 from Scratch
class VGG16(nn.Module):
    def __init__(self, num_classes):
        super(VGG16, self).__init__()
        self.layer1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU())
        self.layer2 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(), 
            nn.MaxPool2d(kernel_size=2, stride=2))
        self.layer3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU())
        self.layer4 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))
        self.layer5 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU())
        self.layer6 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU())
        self.layer7 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))
        self.layer8 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU())
        self.layer9 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU())
        self.layer10 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))
        self.layer11 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU())
        self.layer12 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU())
        self.layer13 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))
        self.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(7*7*512, 4096),
            nn.ReLU())
        self.fc1 = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(4096, 4096),
            nn.ReLU())
        self.fc2= nn.Sequential(
            nn.Linear(4096, num_classes))
        
    def forward(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.layer5(out)
        out = self.layer6(out)
        out = self.layer7(out)
        out = self.layer8(out)
        out = self.layer9(out)
        out = self.layer10(out)
        out = self.layer11(out)
        out = self.layer12(out)
        out = self.layer13(out)
        out = out.reshape(out.size(0), -1)
        out = self.fc(out)
        out = self.fc1(out)
        out = self.fc2(out)
        return out

from torchvision.models import vgg16
from torchvision.models import resnet50

def train(model, device, train_loader, optimizer):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    for images, labels in tqdm(train_loader, total=len(train_loader), ncols=100):
        images = images.to(device)
        labels = labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward and optimize
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        _, predicted = torch.max(outputs.data, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)
        total_loss += loss

    avg_loss = total_loss / total
    acc = correct / total
    return acc, avg_loss


def test(model, device, test_loader):
    model.eval()
    with torch.no_grad():
        total_loss = 0
        correct = 0
        total = 0
        for images, labels in tqdm(test_loader, total=len(test_loader), ncols=100):
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            _, predicted = torch.max(outputs.data, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
            total_loss += loss
            # del images, labels, outputs

    avg_loss = total_loss / total
    acc = correct / total
    return acc, avg_loss

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def main():
    # Training settings
    parser = argparse.ArgumentParser(description='PyTorch MNIST Example')
    parser.add_argument('--batch-size', type=int, default=16, metavar='N',
                        help='input batch size for training (default: 16)')
    parser.add_argument('--test-batch-size', type=int, default=16, metavar='N',
                        help='input batch size for testing (default: 16)')
    parser.add_argument('--epochs', type=int, default=50, metavar='N',
                        help='number of epochs to train (default: 14)')
    parser.add_argument('--tolerance', type=float, default=5, metavar='M',
                        help='Max count of tolerance when acc decrease (default: 5)')
    parser.add_argument('--lr', type=float, default=1.0, metavar='LR',
                        help='learning rate (default: 1.0)')
    parser.add_argument('--gamma', type=float, default=0.7, metavar='M',
                        help='Learning rate step gamma (default: 0.7)')
    parser.add_argument('--no-cuda', action='store_true', default=False,
                        help='disables CUDA training')
    parser.add_argument('--no-mps', action='store_true', default=False,
                        help='disables macOS GPU training')
    parser.add_argument('--dry-run', action='store_true', default=False,
                        help='quickly check a single pass')
    parser.add_argument('--seed', type=int, default=42, metavar='S',
                        help='random seed (default: 42)')
    parser.add_argument('--log-interval', type=int, default=10, metavar='N',
                        help='how many batches to wait before logging training status')
    parser.add_argument('--save-model', action='store_true', default=False,
                        help='For Saving the current Model')

    args = parser.parse_args()
    print('args:', args)
    use_cuda = not args.no_cuda and torch.cuda.is_available()

    setup_seed(args.seed)

    if use_cuda:
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    train_kwargs = {'batch_size': args.batch_size}
    test_kwargs = {'batch_size': args.test_batch_size}
    if use_cuda:
        cuda_kwargs = {
            'num_workers': 2,
            'pin_memory': True,
            'shuffle': True
        }
        train_kwargs.update(cuda_kwargs)
        test_kwargs.update(test_kwargs)

    normalize = transforms.Normalize(
        mean=[0.4914, 0.4822, 0.4465],
        std=[0.2023, 0.1994, 0.2010],
    )
    # define transforms
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        normalize,
    ])

    train_dataset = datasets.CIFAR100('../data', train=True, download=True, transform=transform)
    test_dataset = datasets.CIFAR100('../data', train=False, download=True, transform=transform)
    train_sampler = SubsetRandomSampler(list(range(len(train_dataset))))
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, sampler=train_sampler)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=args.test_batch_size)
    num_classes = len(train_dataset.classes)
    print('num_classes:', num_classes)

    # model = VGG16(num_classes).to(device)
    model = resnet50()
    # [How to modify a pretrained model](https://discuss.pytorch.org/t/how-to-replace-all-relu-activations-in-a-pretrained-network/31591/11)
    def replace_activation_fun(module, name):
        '''
        Recursively put desired batch norm in nn.module module.

        set module = net to start code.
        '''
        # go through all attributes of module nn.module (e.g. network or layer) and put batch norms if present
        for attr_str in dir(module):
            target_attr = getattr(module, attr_str)
            if type(target_attr) == torch.nn.ReLU:
                print('replaced: ', name, attr_str)
                # new_activation_fun = torch.nn.BatchNorm2d(target_attr.num_features, target_attr.eps, target_attr.momentum, target_attr.affine, track_running_stats=False)
                # new_activation_fun = torch.nn.Sigmoid()
                new_activation_fun = Sigmoid2()
                setattr(module, attr_str, new_activation_fun)

        # iterate through immediate child modules. Note, the recursion is done by our code no need to use named_modules()
        for name, immediate_child_module in module.named_children():
            replace_activation_fun(immediate_child_module, name)

    replace_activation_fun(model, 'model')

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    # model = vgg16()
    # model.
    model = model.to(device)
    summary(model, input_size=(3, 224, 224))
    
    optimizer = optim.Adadelta(model.parameters(), lr=args.lr)

    scheduler = StepLR(optimizer, step_size=1, gamma=args.gamma)
    best_acc = 0
    tolerance_count = 0
    for epoch in range(1, args.epochs + 1):
        train_trajectory_acc, train_trajectory_loss = train(model, device, train_loader, optimizer)
        train_acc, train_loss = test(model, device, train_loader)
        test_acc, test_loss = test(model, device, test_loader)
        print(f'train_trajectory_acc={train_trajectory_acc:.4f}, train_trajectory_loss={train_trajectory_loss:.6f}, train_acc={train_acc:.4f}, train_loss={train_loss:.6f}, test_acc={test_acc:.4f}, test_loss={test_loss:.6f}')
        if test_acc < best_acc:
            tolerance_count += 1
            print('tolerance_count =', tolerance_count)
            if tolerance_count > args.tolerance:
                print('Early stop:', epoch)
                break
        else:
            tolerance_count = 0
            print(f'Get new best_acc={test_acc}, clear tolerance_count to 0!')
            best_acc = test_acc
        scheduler.step()
    print('Finally best test acc: {:.2f}'.format(best_acc))

    if args.save_model:
        torch.save(model.state_dict(), "cifar_vgg16.pt")


if __name__ == '__main__':
    main()
