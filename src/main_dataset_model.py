from __future__ import print_function

import os
import time
import math
import random
import argparse
from tqdm import tqdm

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch import Tensor
from torchvision import datasets, transforms
from torch.optim.lr_scheduler import StepLR, ConstantLR
from transformers import get_linear_schedule_with_warmup
from torch.utils.data.sampler import SubsetRandomSampler
from torchinfo import summary
from torch.utils.tensorboard import SummaryWriter

import sympy
from sympy.abc import x, y
from sympy.plotting import plot
from IPython.core.display import display

from torchvision.models import vgg13
from torchvision.models import vgg16
from torchvision.models import vgg19
from torchvision.models import resnet34
from torchvision.models import resnet50
from torchvision.models import resnet101

# from torchvision.models import inception_v3  # 激活函数替换不了
from torchvision.models import mobilenet_v2
from torchvision.models import mobilenet_v3_small
from torchvision.models import mobilenet_v3_large
from torchvision.models import densenet121
from torchvision.models import densenet161
from torchvision.models import densenet201

# from torchvision.models import shufflenet_v2_x1_0
# from torchvision.models import efficientnet_b0
# from prefetch_generator import BackgroundGenerator

torch.backends.cudnn.benchmark = True

MAX_VALUE = 10**9

def train(train_loader, model, loss_fcn, device, optimizer):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    error_loss_arr = []
    for images, labels in tqdm(train_loader, total=len(train_loader), ncols=50):
        # 可以试试在这里创建几个异步的进程，预先加载后续会用到的图片。让其在操作系统的内存中有缓存。
        # 把i+N到i+N+M的图片都使用异步工具，预先加载
        images = images.to(device)
        labels = labels.to(device)
        outputs = model(images)
        total += labels.size(0)
        if str(type(model)).split(".")[-1].startswith("Inception"):
            outputs = outputs[0]
        loss = loss_fcn(outputs, labels)
        loss_np = loss.detach().cpu().numpy()
        if loss_np >= 0 or loss_np <= 0:
            # Backward and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            _, predicted = torch.max(outputs.data, 1)
            correct += (predicted == labels).sum().item()
            total_loss += loss
        else:
            error_loss_arr.append(str(loss_np))
        del images, labels
    if error_loss_arr:
        error_loss_arr_unique = list(set(error_loss_arr))
        print("error_loss_arr:", len(error_loss_arr), "error_loss_arr_unique:", len(error_loss_arr_unique), error_loss_arr_unique[:5])
    if total_loss == 0:
        return 0, MAX_VALUE
    avg_loss = total_loss / total
    acc = correct / total
    return acc, avg_loss


def evaluate(test_loader, model, loss_fcn, device):
    model.eval()
    with torch.no_grad():
        total_loss = 0
        correct = 0
        total = 0
        error_loss_arr = []
        for images, labels in tqdm(test_loader, total=len(test_loader), ncols=50):
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            total += labels.size(0)
            loss = loss_fcn(outputs, labels)
            loss_np = loss.detach().cpu().numpy()
            if loss_np >= 0 or loss_np <= 0:
                _, predicted = torch.max(outputs.data, 1)
                correct += (predicted == labels).sum().item()
                total_loss += loss
            else:
                error_loss_arr.append(str(loss_np))
            del images, labels
        if error_loss_arr:
            error_loss_arr_unique = list(set(error_loss_arr))
            print("error_loss_arr:", len(error_loss_arr), "error_loss_arr_unique:", len(error_loss_arr_unique), error_loss_arr_unique[:5])
        if total_loss == 0:
            return 0, MAX_VALUE
        avg_loss = total_loss / total
        acc = correct / total
        return acc, avg_loss


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def main(args):
    print("args:", args)

    # run_name
    if args.time_str:
        time_str = args.time_str
    else:
        time_str = time.strftime("%Y%m%d-%H%M%S", time.localtime())
    if args.activation_fun in ["Sigmoid3", "Sigmoid4", "Sigmoid5"]:
        params_str = f"bm-{args.base_model}_ds-{args.dataset}_af-{args.activation_fun}_alpha-{args.alpha}"
    else:
        params_str = f"bm-{args.base_model}_ds-{args.dataset}_af-{args.activation_fun}"
    run_name = f"activation-function_{params_str}_{time_str}"
    print("run_name:", run_name)

    # Setup seed
    setup_seed(args.seed)
    # Folder
    cwd = os.getcwd()
    rawdata_folder = os.path.join(cwd, "rawdata")
    output_folder = os.path.join(cwd, "output")
    model_folder = os.path.join(cwd, "model")
    log_folder = os.path.join(cwd, "log")
    for folder in [model_folder, output_folder, log_folder]:
        if os.path.exists(folder):
            continue
        os.makedirs(folder)
        print("Created folder:", folder)

    if args.device:
        args.device = torch.device(args.device)
    else:
        args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("args.device:", args.device)

    def sigmoid(x: torch.tensor):
        y = 1 / (1 + torch.exp(-x))
        return y

    def sigmoid_2(x: torch.tensor):
        y = 1 / (1 + torch.exp(-x)) * 0.5 * torch.pow(x, 2)
        return y

    def sigmoid_3(x: torch.tensor):
        y = 1 / (1 + torch.exp(-x)) * args.alpha * torch.pow(x, 3)
        return y

    def sigmoid_4(x: torch.tensor):
        y = torch.pow(x, 2) * torch.exp(-x) / ((1 + torch.exp(-x)) ** 2) + args.alpha * x / (1 + torch.exp(-x))
        return y

    def sigmoid_5(x: torch.tensor, alpha):
        y = torch.pow(x, 2) * torch.exp(-x) / ((1 + torch.exp(-x)) ** 2) + alpha * x / (1 + torch.exp(-x))
        return y

    def sigmoid_6(x: torch.tensor):
        y = 0.5 * torch.pow(x, 2) / (1 + torch.exp(-x))
        return y

    def sigmoid_7(x: torch.tensor):
        y = torch.pow(x, 2) * torch.exp(-x) / ((1 + torch.exp(-x)) ** 2) + args.alpha * x / (1 + torch.exp(-x)) + 0.1 * x
        return y

    def sigmoid_8(x: torch.tensor):
        y = 0.5 * torch.pow(x, 2) * torch.exp(-x) / ((1 + torch.exp(-x)) ** 2) + args.alpha * x / (1 + torch.exp(-x)) + 0.17 * x
        return y

    def sigmoid_9(x: torch.tensor):
        # 约等于SiLU
        y = x * torch.exp(-x) / ((1 + torch.exp(-x)) ** 2) + args.alpha * x / (1 + torch.exp(-x))
        return y

    def silu(x: torch.tensor):
        # 约等于SiLU
        y = x / (1 + torch.exp(-x))
        return y

    def silu0_8(x: torch.tensor):
        # 约等于SiLU
        y = -0.8 * x * torch.exp(-x) / ((1 + torch.exp(-x)) ** 2) + args.alpha * x / (1 + torch.exp(-x))
        return y

    def silu1_0(x: torch.tensor):
        # 约等于SiLU
        y = -1.0 * x * torch.exp(-x) / ((1 + torch.exp(-x)) ** 2) + args.alpha * x / (1 + torch.exp(-x))
        return y

    def silu1_2(x: torch.tensor):
        # 约等于SiLU
        y = -1.2 * x * torch.exp(-x) / ((1 + torch.exp(-x)) ** 2) + args.alpha * x / (1 + torch.exp(-x))
        return y

    def silu1_4(x: torch.tensor):
        # 约等于SiLU
        y = -1.4 * x * torch.exp(-x) / ((1 + torch.exp(-x)) ** 2) + args.alpha * x / (1 + torch.exp(-x))
        return y

    def tanh(x: torch.tensor):
        y = (1 - torch.exp(-x)) / (1 + torch.exp(-x))
        return y

    def tanh_2(x: torch.tensor):
        y = (1 - torch.exp(-x)) / (1 + torch.exp(-x)) * 0.5 * torch.pow(x, 2)
        return y

    def tanh_3(x: torch.tensor):
        y = (1 - torch.exp(-x)) / (1 + torch.exp(-x)) * 0.5 * torch.pow(x, 3)
        return y

    def mish(x: torch.tensor):
        # https://blog.csdn.net/magic_ll/article/details/114940262
        # y = x * torch.tanh(torch.nn.Softplus(x))
        # x*np.tanh(np.log(1+np.exp(x)))
        y = x * torch.tanh(torch.log(1 + torch.exp(x)))
        return y

    def swish(x, beta):
        # https://zhuanlan.zhihu.com/p/481991088
        return x / (1 + torch.exp(-beta * x))

    def dswish(x, beta):
        # https://zhuanlan.zhihu.com/p/481991088
        return torch.sigmoid(beta * x) + beta * x * (torch.sigmoid(beta * x) * (1 - torch.sigmoid(beta * x)))

    def sigmoid_elu(x):
        # https://zhuanlan.zhihu.com/p/481991088
        return torch.sigmoid(x) + x / (1 + torch.exp(-1.5 * x)) - 0.5

    class Sigmoid2(nn.Module):
        def forward(self, input: Tensor) -> Tensor:
            return sigmoid_2(input)

    class Sigmoid3(nn.Module):
        def forward(self, input: Tensor) -> Tensor:
            return sigmoid_3(input)

    class Sigmoid4(nn.Module):
        def forward(self, input: Tensor) -> Tensor:
            return sigmoid_4(input)

    # class Sigmoid5(nn.Module):
    #     def __init__(self, init: float = 1.0,
    #                  device=None, dtype=None) -> None:
    #         factory_kwargs = {'device': device, 'dtype': dtype}
    #         super().__init__()
    #         self.init = init
    #         self.alpha = nn.Parameter(torch.ones(1, **factory_kwargs))  # 有问题，训练不了几下就变成nan了
    #         self.reset_parameters()

    #     def reset_parameters(self):
    #         torch.nn.init.constant_(self.alpha, self.init)

    #     def forward(self, input: Tensor) -> Tensor:
    #         return sigmoid_5(input, self.alpha)

    class Sigmoid5(nn.Module):
        __constants__ = ["num_parameters"]
        num_parameters: int

        def __init__(self, num_parameters: int = 1, init: float = 1.0) -> None:
            self.num_parameters = num_parameters
            super(Sigmoid5, self).__init__()
            self.weight = nn.Parameter(torch.Tensor(num_parameters).fill_(init))

        def forward(self, input: Tensor) -> Tensor:
            return sigmoid_5(input, self.weight)

        def extra_repr(self) -> str:
            return "num_parameters={}".format(self.num_parameters)

    class Sigmoid6(nn.Module):
        def forward(self, input: Tensor) -> Tensor:
            return sigmoid_6(input)

    class Sigmoid7(nn.Module):
        def forward(self, input: Tensor) -> Tensor:
            return sigmoid_7(input)

    class Sigmoid8(nn.Module):
        def forward(self, input: Tensor) -> Tensor:
            return sigmoid_8(input)

    class Sigmoid9(nn.Module):
        def forward(self, input: Tensor) -> Tensor:
            return sigmoid_9(input)

    class SiLU(nn.Module):
        def forward(self, input: Tensor) -> Tensor:
            return silu(input)

    class SiLU0_8(nn.Module):
        def forward(self, input: Tensor) -> Tensor:
            return silu0_8(input)

    class SiLU1_0(nn.Module):
        def forward(self, input: Tensor) -> Tensor:
            return silu1_0(input)

    class SiLU1_2(nn.Module):
        def forward(self, input: Tensor) -> Tensor:
            return silu1_2(input)

    class SiLU1_4(nn.Module):
        def forward(self, input: Tensor) -> Tensor:
            return silu1_4(input)

    class Tanh2(nn.Module):
        def forward(self, input: Tensor) -> Tensor:
            return tanh_2(input)

    class Mish(nn.Module):
        def forward(self, input: Tensor) -> Tensor:
            return mish(input)

    class Swish(nn.Module):
        __constants__ = ["num_parameters"]
        num_parameters: int

        def __init__(self, num_parameters: int = 1, init: float = 1.0) -> None:
            self.num_parameters = num_parameters
            super(Swish, self).__init__()
            self.weight = nn.Parameter(torch.Tensor(num_parameters).fill_(init))

        def forward(self, input: Tensor) -> Tensor:
            return swish(input, self.weight)

        def extra_repr(self) -> str:
            return "num_parameters={}".format(self.num_parameters)

    class Dswish(nn.Module):
        __constants__ = ["num_parameters"]
        num_parameters: int

        def __init__(self, num_parameters: int = 1, init: float = 1.0) -> None:
            self.num_parameters = num_parameters
            super(Dswish, self).__init__()
            self.weight = nn.Parameter(torch.Tensor(num_parameters).fill_(init))

        def forward(self, input: Tensor) -> Tensor:
            return dswish(input, self.weight)

        def extra_repr(self) -> str:
            return "num_parameters={}".format(self.num_parameters)

    class SigmoidElu(nn.Module):
        def forward(self, input: Tensor) -> Tensor:
            return sigmoid_elu(input)

    # nn.ReLU() = nn.ReLU()
    # nn.ReLU() = nn.Sigmoid()
    plot_span = 10
    if args.activation_fun == "Sigmoid3":
        # y = 1 / (1 + torch.exp(-x)) * args.alpha * torch.pow(x, 3)
        expr = 1 / (1 + sympy.exp(-x)) * args.alpha * x**3
        display(expr)
        plot(expr, (x, -plot_span, plot_span))
    elif args.activation_fun == "Sigmoid4":
        # y = torch.pow(x, 2) * torch.exp(-x) / ((1 + torch.exp(-x)) ** 2) + args.alpha * x / (1 + torch.exp(-x))
        expr = x**2 * sympy.exp(-x) / ((1 + sympy.exp(-x)) ** 2) + args.alpha * x / (1 + sympy.exp(-x))
        display(expr)
        plot(expr, (x, -plot_span, plot_span))
    elif args.activation_fun == "Sigmoid5":
        # Sigmoid5参数可训练的Sigmoid4
        # y = torch.pow(x, 2) * torch.exp(-x) / ((1 + torch.exp(-x)) ** 2) + alpha * x / (1 + torch.exp(-x))
        expr = x**2 * sympy.exp(-x) / ((1 + sympy.exp(-x)) ** 2) + 1 * x / (1 + sympy.exp(-x))
        display(expr)
        plot(expr, (x, -plot_span, plot_span))
    elif args.activation_fun == "Sigmoid6":
        # y = 0.5 * torch.pow(x, 2) / (1 + torch.exp(-x))
        expr = 0.5 * x**2 / (1 + sympy.exp(-x))
        display(expr)
        plot(expr, (x, -plot_span, plot_span))
    elif args.activation_fun == "Sigmoid7":
        # y = 0.5 * torch.pow(x, 2) / (1 + torch.exp(-x))
        expr = x**2 * sympy.exp(-x) / ((1 + sympy.exp(-x)) ** 2) + args.alpha * x / (1 + sympy.exp(-x)) + 0.1 * x
        display(expr)
        plot(expr, (x, -plot_span, plot_span))
    elif args.activation_fun == "Sigmoid8":
        expr = 0.5 * x**2 * sympy.exp(-x) / ((1 + sympy.exp(-x)) ** 2) + args.alpha * x / (1 + sympy.exp(-x)) + 0.17 * x
        display(expr)
        plot(expr, (x, -plot_span, plot_span))
    elif args.activation_fun == "Sigmoid9":
        expr = x * sympy.exp(-x) / ((1 + sympy.exp(-x)) ** 2) + args.alpha * x / (1 + sympy.exp(-x))
        display(expr)
        plot(expr, (x, -plot_span, plot_span))
    elif args.activation_fun == "SiLU":
        expr = x / (1 + sympy.exp(-x))
        display(expr)
        plot(expr, (x, -plot_span, plot_span))
    elif args.activation_fun == "SiLU0_8":
        expr = -0.8 * x * sympy.exp(-x) / ((1 + sympy.exp(-x)) ** 2) + args.alpha * x / (1 + sympy.exp(-x))
        display(expr)
        plot(expr, (x, -plot_span, plot_span))
    elif args.activation_fun == "SiLU1_0":
        expr = -1.0 * x * sympy.exp(-x) / ((1 + sympy.exp(-x)) ** 2) + args.alpha * x / (1 + sympy.exp(-x))
        display(expr)
        plot(expr, (x, -plot_span, plot_span))
    elif args.activation_fun == "SiLU1_2":
        expr = -1.2 * x * sympy.exp(-x) / ((1 + sympy.exp(-x)) ** 2) + args.alpha * x / (1 + sympy.exp(-x))
        display(expr)
        plot(expr, (x, -plot_span, plot_span))
    elif args.activation_fun == "SiLU1_4":
        expr = -1.4 * x * sympy.exp(-x) / ((1 + sympy.exp(-x)) ** 2) + args.alpha * x / (1 + sympy.exp(-x))
        display(expr)
        plot(expr, (x, -plot_span, plot_span))
    elif args.activation_fun == "Mish":
        # x * torch.tanh(torch.log(1 + torch.exp(x)))
        expr = x * sympy.tanh(sympy.log(1 + sympy.exp(x)))
        display(expr)
        plot(expr, (x, -plot_span, plot_span))
    elif args.activation_fun == "Swish":
        # x / (1 + torch.exp(-beta * x))
        expr = x / (1 + sympy.exp(-1 * x))
        display(expr)
        plot(expr, (x, -plot_span, plot_span))
    elif args.activation_fun == "Dswish":  # 报错
        # torch.sigmoid(beta * x) + beta * x * (torch.sigmoid(beta * x) * (1 - torch.sigmoid(beta * x)))
        # sigmoid_expr = 1 / (1 + sympy.exp(-x))
        expr = 1 / (1 + sympy.exp(-(args.alpha * x))) + args.alpha * x * (1 / (1 + sympy.exp(-(args.alpha * x)))) * (1 - 1 / (1 + sympy.exp(-(args.alpha * x))))
        display(expr)
        plot(expr, (x, -plot_span, plot_span))
    elif args.activation_fun == "SigmoidElu":  # 报错
        # torch.sigmoid(beta * x) + beta * x * (torch.sigmoid(beta * x) * (1 - torch.sigmoid(beta * x)))
        # sigmoid_expr = 1 / (1 + sympy.exp(-x))
        expr = 1 / (1 + sympy.exp(-x)) - 0.5 + x / (1 + sympy.exp(-1.5 * x))
        display(expr)
        plot(expr, (x, -plot_span, plot_span))

    if args.activation_fun in [
        "Sigmoid3",
        "Sigmoid4",
        "Sigmoid5",
        "Sigmoid6",
        "Sigmoid7",
        "Sigmoid8",
        "Sigmoid9",
        "SiLU",
        "SiLU0_8",
        "SiLU1_0",
        "SiLU1_2",
        "SiLU1_4",
        "Mish",
        "Swish",
        # "Dswish",
        "SigmoidElu",
    ]:
        n = 2
        for i in range(n):
            expr = sympy.diff(expr)
            display("%s阶导数" % (i + 1), expr)
            # for val in point_arr:
            #     print(val, '\t-->', expr.subs(x, val))
            plot(expr, (x, -plot_span, plot_span))

    from modified_resnet.cutout import Cutout

    if args.dataset in ["CIFAR10", "CIFAR100"]:
        resize = 32
    else:
        resize = 224

    # test_transforms = transforms.Compose(
    #     [
    #         transforms.Resize((resize, resize)),
    #         transforms.ToTensor(),
    #         transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    #     ]
    # )
    # train_transforms = transforms.Compose(
    #     [
    #         transforms.Resize((resize, resize)),
    #         transforms.RandomCrop(resize, padding=4),  # 先四周填充0，在吧图像随机裁剪成resize*resize
    #         transforms.RandomHorizontalFlip(),  # 图像一半的概率翻转，一半的概率不翻转
    #         transforms.ToTensor(),
    #         transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),  # R,G,B每层的归一化用到的均值和方差
    #         Cutout(n_holes=1, length=16),
    #     ]
    # )

    def get_train_transforms(resize):
        train_transforms = transforms.Compose(
            [
                transforms.Resize((resize, resize)),
                transforms.RandomCrop(resize, padding=4),  # 先四周填充0，在吧图像随机裁剪成resize*resize
                transforms.RandomHorizontalFlip(),  # 图像一半的概率翻转，一半的概率不翻转
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),  # R,G,B每层的归一化用到的均值和方差
                Cutout(n_holes=1, length=16),
            ]
        )
        return train_transforms

    def get_test_transforms(resize):
        test_transforms = transforms.Compose(
            [
                transforms.Resize((resize, resize)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        return test_transforms

    if args.dataset.lower() == "CIFAR10".lower():
        # 长宽都是32
        resize = 32
        train_dataset = datasets.CIFAR10("../data", train=True, download=True, transform=get_train_transforms(resize))
        test_dataset = datasets.CIFAR10("../data", train=False, download=True, transform=get_test_transforms(resize))
        num_classes = len(train_dataset.classes)
    elif args.dataset.lower() == "CIFAR100".lower():
        # 长宽都是32
        resize = 32
        train_dataset = datasets.CIFAR100("../data", train=True, download=True, transform=get_train_transforms(resize))
        test_dataset = datasets.CIFAR100("../data", train=False, download=True, transform=get_test_transforms(resize))
        num_classes = len(train_dataset.classes)
    elif args.dataset.lower() == "PCAM".lower():
        # 长宽都是96
        resize = 96
        train_dataset = datasets.PCAM("../data", split="train", download=True, transform=get_train_transforms(resize))
        test_dataset = datasets.PCAM("../data", split="test", download=True, transform=get_test_transforms(resize))
        # class_arr = []
        # for _, label in tqdm(test_dataset, ncols=50):
        #     class_arr.append(label)
        # num_classes = len(set(class_arr))
        num_classes = 2
    elif args.dataset.lower() == "Food101".lower():
        # ref: https://github.com/Prakhar998/food-101
        # 长宽都是512
        resize = 512
        train_dataset = datasets.Food101("../data", split="train", download=True, transform=get_train_transforms(resize))
        test_dataset = datasets.Food101("../data", split="test", download=True, transform=get_test_transforms(resize))
        num_classes = len(train_dataset.classes)
    elif args.dataset.lower() == "Flowers102".lower():
        # ref: https://pytorch.org/vision/stable/generated/torchvision.datasets.Flowers102.html#torchvision.datasets.Flowers102
        # 长宽都在500左右
        resize = 512  # 224
        train_dataset = datasets.Flowers102("../data", split="train", download=True, transform=get_train_transforms(resize))
        test_dataset = datasets.Flowers102("../data", split="test", download=True, transform=get_test_transforms(resize))
        num_classes = len(set(train_dataset._labels))
    elif args.dataset.lower() == "DTD".lower():
        # Describable Textures Dataset (DTD) 纹理识别数据集
        # DTD由5640幅图像组成，包含47个类别，每个类别有120张图片，图像大小在300x300到640x640之间，图像包含至少90%的表面表示类别属性。
        resize = 512  # 224
        train_dataset = datasets.DTD("../data", split="train", download=True, transform=get_train_transforms(resize))
        test_dataset = datasets.DTD("../data", split="test", download=True, transform=get_test_transforms(resize))
        num_classes = len(set(train_dataset._labels))
    elif args.dataset.lower() == "GTSRB".lower():
        # German Traffic Sign Recognition Benchmark (GTSRB) Dataset 德国交通标志检测数据集
        # 包括43个类别的交通标志，超过50000张图像，其中训练集39209张，测试集12630张。图片大小为30左右。
        resize = 30
        train_dataset = datasets.GTSRB("../data", split="train", download=True, transform=get_train_transforms(resize))
        test_dataset = datasets.GTSRB("../data", split="test", download=True, transform=get_test_transforms(resize))
        num_classes = len(set([label for data, label in train_dataset]))
    elif args.dataset == "FGVCAircraft":
        # FGVC Aircraft Dataset
        # FGVC-Aircraft包含10200张飞机图像，其中有100 种不同的飞机型号，每个型号都有102张图像，数据集等分为训练、验证、测试数据集。
        # 飞机标签按四个级别的层次结构进行组织：Model-Varient-Family-Manufacturer，Varient有102个类别，Family有70个类别，Manufacturer有41个类别。
        # 手动下载链接，并解压到 root 文件夹下：https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/archives/fgvc-aircraft-2013b.tar.gz
        resize = 512
        train_dataset = datasets.FGVCAircraft("../data", split="train", download=False, transform=get_train_transforms(resize))
        test_dataset = datasets.FGVCAircraft("../data", split="test", download=False, transform=get_test_transforms(resize))
        num_classes = len(set(train_dataset._labels))
    elif args.dataset == "StanfordCars":
        # Stanford Cars Dataset
        # 该数据集包含196 种汽车类别的16185张图像，训练集8144 张，测试集8041张。
        # 参考：https://tanxy.club/2023/torchvision_for_stanfordcars_error 需要手动下载数据集文件
        resize = 224
        train_dataset = datasets.StanfordCars("../data", split="train", download=False, transform=get_train_transforms(resize))
        test_dataset = datasets.StanfordCars("../data", split="test", download=False, transform=get_test_transforms(resize))
        num_classes = len(set([label for data, label in train_dataset]))
    elif args.dataset.lower() == "ImageNet".lower():
        # note::
        # Before using this class, it is required to download ImageNet 2012 dataset from
        # `here <https://image-net.org/challenges/LSVRC/2012/2012-downloads.php>`_ and
        # place the files ``ILSVRC2012_devkit_t12.tar.gz`` and ``ILSVRC2012_img_train.tar``
        # or ``ILSVRC2012_img_val.tar`` based on ``split`` in the root directory.
        # 需要从ImageNet官网，手动下载数据文件放到root指定的位置
        # 百度云盘下载：https://pan.baidu.com/s/1MEjNh6evha2hcdrQXjNv8w?pwd=yzza
        resize = 224
        train_dataset = datasets.ImageNet("../data/ImageNet/data/ImageNet2012", split="train", transform=get_train_transforms(resize))
        test_dataset = datasets.ImageNet("../data/ImageNet/data/ImageNet2012", split="val", transform=get_test_transforms(resize))
        num_classes = 1000  # len(set(train_dataset._labels))
    cpu_count = os.cpu_count()
    print("cpu_count:", cpu_count)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, num_workers=cpu_count, prefetch_factor=2, pin_memory=True, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=args.batch_size, num_workers=cpu_count, prefetch_factor=2, pin_memory=True)

    ## prefetch_generator不好用，提速效果不好
    # class DataLoader:
    #     def __init__(self, data, batch_size, max_prefetch=8):
    #         self.data = data
    #         self.batch_size = batch_size
    #         self.max_prefetch = max_prefetch

    #     def __iter__(self):
    #         return BackgroundGenerator(self.generator(), max_prefetch=self.max_prefetch)

    #     def generator(self):
    #         for i in range(0, len(self.data), self.batch_size):
    #             # yield self.data[i : i + self.batch_size]
    #             feats = torch.stack([self.data[item][0] for item in range(i, i + self.batch_size)])
    #             labels = torch.tensor([self.data[item][1] for item in range(i, i + self.batch_size)])
    #             yield feats, labels

    #     def __len__(self):
    #         return int(np.ceil(len(self.data) / self.batch_size))

    # train_loader = DataLoader(train_dataset, args.batch_size, max_prefetch=256)
    # test_loader = DataLoader(test_dataset, args.batch_size, max_prefetch=256)

    print("train_dataset:", len(train_dataset))
    print("test_dataset:", len(test_dataset))
    print("train_loader:", len(train_loader))
    print("test_loader:", len(test_loader))
    print("num_classes:", num_classes)

    # model = VGG16(num_classes).to(device)
    if args.base_model.lower() == "vgg16".lower():
        model = vgg16()
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    elif args.base_model.lower() == "modified_resnet18".lower():
        # 这个用来验证整体的代码时没问题的。其他模型评分较低，是torch自带的模型在这个数据集上，就是这个评分。整套代码，用于做控制变量法的对照组是没有问题的。
        # 参考来源：https://github.com/ZOMIN28/ResNet18_Cifar10_95.46/tree/main
        from modified_resnet.ResNet import ResNet18

        model = ResNet18()
        """
        ResNet18网络的7x7降采样卷积和池化操作容易丢失一部分信息,
        所以在实验中我们将7x7的降采样层和最大池化层去掉,替换为一个3x3的降采样卷积,
        同时减小该卷积层的步长和填充大小
        """
        model.conv1 = nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3, stride=1, padding=1, bias=False)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        a = 10
    elif args.base_model.lower() == "resnet34".lower():
        model = resnet34()
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        a = 10
    # elif args.base_model == 'inception_v3':
    #     model = inception_v3()
    #     in_features = model.fc.in_features
    #     model.fc = nn.Linear(in_features, num_classes)
    #     a = 10
    elif args.base_model.lower() == "mobilenet-v2".lower():
        model = mobilenet_v2()
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        a = 10
    elif args.base_model.lower() == "densenet121".lower():
        model = densenet121()
        in_features = model.classifier.in_features
        model.classifier = nn.Sequential(nn.Linear(in_features, num_classes))
        a = 10

    def get_activation_fun(activation_fun_name):
        if activation_fun_name.lower() == "ReLU".lower():
            activation_fun = torch.nn.ReLU()
        elif activation_fun_name.lower() == "LeakyReLU".lower():
            activation_fun = torch.nn.LeakyReLU()
        elif activation_fun_name.lower() == "ELU".lower():
            activation_fun = torch.nn.ELU()
        elif activation_fun_name.lower() == "GELU".lower():
            activation_fun = torch.nn.GELU()
        elif activation_fun_name.lower() == "PReLU".lower():
            activation_fun = torch.nn.PReLU()
        elif activation_fun_name.lower() == "Sigmoid".lower():
            activation_fun = torch.nn.Sigmoid()
        elif activation_fun_name.lower() == "Softplus".lower():
            activation_fun = torch.nn.Softplus()
        elif activation_fun_name.lower() == "Sigmoid2".lower():
            activation_fun = Sigmoid2()
        elif activation_fun_name.lower() == "Sigmoid3".lower():
            activation_fun = Sigmoid3()
        elif activation_fun_name.lower() == "Sigmoid4".lower():
            activation_fun = Sigmoid4()
        elif activation_fun_name.lower() == "Sigmoid5".lower():
            activation_fun = Sigmoid5()
        elif activation_fun_name.lower() == "Sigmoid6".lower():
            activation_fun = Sigmoid6()
        elif activation_fun_name.lower() == "Sigmoid7".lower():
            activation_fun = Sigmoid7()
        elif activation_fun_name.lower() == "Sigmoid8".lower():
            activation_fun = Sigmoid8()
        elif activation_fun_name.lower() == "Sigmoid9".lower():
            activation_fun = Sigmoid9()
        elif activation_fun_name.lower() == "SiLU".lower():
            activation_fun = SiLU()
        elif activation_fun_name.lower() == "SiLU0_8".lower():
            activation_fun = SiLU0_8()
        elif activation_fun_name.lower() == "SiLU1_0".lower():
            activation_fun = SiLU1_0()
        elif activation_fun_name.lower() == "SiLU1_2".lower():
            activation_fun = SiLU1_2()
        elif activation_fun_name.lower() == "SiLU1_4".lower():
            activation_fun = SiLU1_4()
        elif activation_fun_name.lower() == "Tanh".lower():
            activation_fun = torch.nn.Tanh()
        elif activation_fun_name.lower() == "Tanh2".lower():
            activation_fun = Tanh2()
        elif activation_fun_name.lower() == "Mish".lower():
            activation_fun = Mish()
        elif activation_fun_name.lower() == "Swish".lower():
            activation_fun = Swish()
        elif activation_fun_name.lower() == "Dswish".lower():
            activation_fun = Dswish()
        elif activation_fun_name.lower() == "SigmoidElu".lower():
            activation_fun = SigmoidElu()
        else:
            print("Unknow activation_fun_name: %s" % activation_fun_name)
            return
        return activation_fun

    # [How to modify a pretrained model](https://discuss.pytorch.org/t/how-to-replace-all-relu-activations-in-a-pretrained-network/31591/11)
    def replace_activation_fun(module, name, activation_fun_name):
        """
        Recursively put desired batch norm in nn.module module.

        set module = net to start code.
        """
        # go through all attributes of module nn.module (e.g. network or layer) and put batch norms if present
        # print('++', str(type(module)).split('.')[-1])
        for attr_str in dir(module):
            if attr_str == "classifier":
                a = 10
            target_attr = getattr(module, attr_str)
            if str(type(target_attr)).split(".")[-1].startswith("ReLU"):
                print("replaced: ", name, attr_str, "-->", activation_fun_name)
                activation_fun = get_activation_fun(activation_fun_name)
                setattr(module, attr_str, activation_fun)
        # VGG need this method to traverse all layers
        if str(type(module)).split(".")[-1].startswith("Sequential"):
            for i in range(len(module)):
                # print('--', str(type(module[i])).split('.')[-1])
                if str(type(module[i])).split(".")[-1].startswith("ReLU"):
                    print("replaced: ", name, str(type(module[i])), "-->", activation_fun_name)
                    activation_fun = get_activation_fun(activation_fun_name)
                    module[i] = activation_fun

        # iterate through immediate child modules. Note, the recursion is done by our code no need to use named_modules()
        for i, (name, immediate_child_module) in enumerate(module.named_children()):
            # print('**', name, type(immediate_child_module), str(type(immediate_child_module)))
            if name == "features":
                a = 10
            if str(type(immediate_child_module)).split(".")[-1].startswith("ReLU"):
                print("replaced: ", name, str(type(module[i])), "-->", activation_fun_name)
                activation_fun = get_activation_fun(activation_fun_name)
                module[i] = activation_fun
                a = 10
            replace_activation_fun(immediate_child_module, name, activation_fun_name)

    if str(args.activation_fun) != "None":
        replace_activation_fun(model, "model", args.activation_fun)

    # model = model.to('cpu')
    # summary(model, input_size=(3, image_size, image_size), batch_size=args.batch_size, device='cpu')
    # summary(model, input_size=(args.batch_size, 3, image_size, image_size), depth=10)
    # summary(model, input_size=(args.batch_size, *train_dataset[0][0].shape), depth=10)
    model = model.to(args.device)

    # training
    loss_fcn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=args.lr_reduce_factor, patience=args.lr_schedule_patience, verbose=True)

    # training loop
    log_dir = os.path.join(log_folder, run_name)
    writer = SummaryWriter(log_dir=log_dir)
    best_acc = -1
    for epoch in range(1, args.epochs + 1):
        curr_lr = optimizer.param_groups[0]["lr"]
        print("epoch: %03d/%03d" % (epoch, args.epochs), "lr:", curr_lr, "*" * 30)
        train(train_loader, model, loss_fcn, args.device, optimizer)
        train_acc, train_loss = evaluate(train_loader, model, loss_fcn, args.device)
        test_acc, test_loss = evaluate(test_loader, model, loss_fcn, args.device)
        print(f"train_acc: {train_acc:.4f}, train_loss: {train_loss:.4f}")
        print(f"test_acc : {test_acc:.4f}, test_loss : {test_loss:.4f}")
        writer.add_scalar("train/_acc", train_acc, epoch)
        writer.add_scalar("train/_loss", train_loss, epoch)
        writer.add_scalar("test/_acc", test_acc, epoch)
        writer.add_scalar("test/_loss", test_loss, epoch)
        writer.add_scalar("learning_rate", curr_lr, epoch)
        if best_acc <= test_acc:
            best_acc = test_acc
            print(f"Get new best_acc={best_acc:.4f}!")
            if args.save_model:
                model_file = os.path.join(model_folder, f"{run_name}.pt")
                torch.save(model, model_file)
                print("Saved model:", model_file)
        scheduler.step(test_loss)
        if curr_lr < args.min_lr:
            break
    print(f"Finally epoch={epoch}, best_acc={best_acc:.4f}")
    print(f"run_name: {run_name}_epoch-{epoch}_ACC-{best_acc:.4f}")


if __name__ == "__main__":
    # Training settings
    # parser = argparse.ArgumentParser(description="Design Activation Function")
    # parser.add_argument("--model-name", type=str, default="vgg16", help="torch predefined model name")
    # parser.add_argument("--dataset-name", type=str, default="CIFAR100", help="torch predefined dataset name")
    # parser.add_argument("--activation-fun", type=str, help="new activation function to replace default activation function")
    # parser.add_argument("--batch-size", type=int, default=4, metavar="N", help="input batch size for training (default: 4)")
    # # parser.add_argument("--test-batch-size", type=int, default=4, metavar="N", help="input batch size for testing (default: 4)")
    # parser.add_argument("--epochs", type=int, default=100, metavar="N", help="number of epochs to train (default: 14)")
    # parser.add_argument("--seed", type=int, default=42, metavar="S", help="random seed (default: 42)")
    # parser.add_argument("--save-model", action="store_true", default=False, help="For Saving the current Model")
    # parser.add_argument("--log-dir", type=str, default="", help="log dir for group of run")
    # parser.add_argument("--device", type=str, default="cuda", help="device")
    # parser.add_argument("--alpha", type=float, default=1.0, metavar="M", help="alpha of sigmoid")

    parser = argparse.ArgumentParser(description="Design Activation Function")
    parser.add_argument("--seed", type=int, default="42", help="seed")
    # ["CIFAR10", "CIFAR100", "Food101", "Flowers102", "DTD", "GTSRB", "PCAM", "ImageNet", "FGVCAircraft", "StanfordCars"],
    parser.add_argument("--dataset", type=str, default="CIFAR10", help="torch predefined dataset name")
    parser.add_argument("--base_model", type=str, default="vgg16", help="torch predefined model name")
    parser.add_argument("--time_str", type=str, default="", help="time_str token if run at jupyter")
    parser.add_argument("--save_model", action="store_true", help="Save model if has flag else not save, default not save model to file")

    parser.add_argument("--epochs", type=int, default=1000, help="number of epochs to train")
    parser.add_argument("--batch_size", type=int, default=8, metavar="N", help="input batch size for training")
    parser.add_argument("--device", type=str, default="", help="device for GPU")
    parser.add_argument("--lr", type=float, default=1e-3, help="lr of optimizer")
    parser.add_argument("--min_lr", type=float, default=1e-6, help="min_lr of optimizer")
    parser.add_argument("--lr_reduce_factor", type=float, default=0.5, help="lr_reduce_factor of scheduler")
    parser.add_argument("--lr_schedule_patience", type=float, default=2, help="lr_schedule_patience of scheduler")

    parser.add_argument("--activation_fun", type=str, default="None", help="new activation function to replace default activation function: ReLU, LeakyReLU, ELU, PReLU, SiLU, Mish, Dswish")
    parser.add_argument("--alpha", type=float, default=1.0, metavar="M", help="alpha of sigmoid")

    args = parser.parse_args()
    main(args)
