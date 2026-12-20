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

from sympy import *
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


def train(train_loader, model, loss_fcn, device, optimizer):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    for images, labels in tqdm(train_loader, total=len(train_loader), ncols=50):
        images = images.to(device)
        labels = labels.to(device)
        outputs = model(images)
        if str(type(model)).split(".")[-1].startswith("Inception"):
            outputs = outputs[0]
        loss = loss_fcn(outputs, labels)

        # Backward and optimize
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        _, predicted = torch.max(outputs.data, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)
        total_loss += loss
        loss_np = loss.detach().cpu().numpy()
        if not (loss_np >= 0 or loss_np <= 0):
            return loss_np, loss_np

    avg_loss = total_loss / total
    acc = correct / total
    return acc, avg_loss


def evaluate(test_loader, model, loss_fcn, device):
    model.eval()
    with torch.no_grad():
        total_loss = 0
        correct = 0
        total = 0
        for images, labels in tqdm(test_loader, total=len(test_loader), ncols=50):
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = loss_fcn(outputs, labels)

            _, predicted = torch.max(outputs.data, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
            total_loss += loss
            # del images, labels, outputs

    avg_loss = total_loss / total
    acc = correct / total
    return acc, avg_loss


def train_all(model, device, train_loader, test_loader, args, optimizer, loss_fcn, scheduler, start_epochs, end_epochs, run_name, writer=None):
    best_acc = 0
    tolerance_count = 0
    for epoch in range(start_epochs + 1, end_epochs + 1):
        learning_rate = optimizer.state_dict()["param_groups"][0]["lr"]
        print("*** {}/{} ***".format(epoch, end_epochs))
        print("learning_rate={:.10f}".format(learning_rate))
        train_trajectory_acc, train_trajectory_loss = train(model, device, train_loader, optimizer, loss_fcn)
        if not (train_trajectory_acc >= 0 or train_trajectory_acc <= 0):
            print("loss is nan:", train_trajectory_acc, train_trajectory_loss)
            if writer is not None:
                writer.add_scalar("learning_rate", learning_rate, epoch)
                writer.add_scalar("train_acc", train_trajectory_acc, epoch)
                writer.add_scalar("train_loss", train_trajectory_loss, epoch)
                writer.add_scalar("test_acc", train_trajectory_acc, epoch)
                writer.add_scalar("test_loss", train_trajectory_loss, epoch)
            return
        train_acc, train_loss = test(model, device, train_loader, loss_fcn)
        test_acc, test_loss = test(model, device, test_loader, loss_fcn)
        print("train_trajectory_acc={:.6f}, train_trajectory_loss={:.6f}".format(train_trajectory_acc, train_trajectory_loss))
        print("train_acc           ={:.6f}, train_loss           ={:.6f}".format(train_acc, train_loss))
        print("test_acc            ={:.6f}, test_loss            ={:.6f}".format(test_acc, test_loss))
        if writer is not None:
            writer.add_scalar("learning_rate", learning_rate, epoch)
            writer.add_scalar("train_acc", train_acc, epoch)
            writer.add_scalar("train_loss", train_loss, epoch)
            writer.add_scalar("test_acc", test_acc, epoch)
            writer.add_scalar("test_loss", test_loss, epoch)

        if test_acc <= best_acc:
            tolerance_count += 1
            print("tolerance_count =", tolerance_count)
            if tolerance_count > args.tolerance:
                print("Early stop:", epoch)
                break
        else:
            tolerance_count = 0
            print("Get new best_acc={:.6f}, clear tolerance_count to 0!".format(test_acc))
            best_acc = test_acc
            if args.save_model:
                torch.save(model.state_dict(), "%s.pt" % run_name)

        # if epoch <= args.warm:
        #     warmup_scheduler.step()
        # else:
        #     scheduler.step()
        scheduler.step()
    print("Finally best test acc: {:.6f}".format(best_acc), run_name)
    return best_acc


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
        params_str = f"{args.base_model}_{args.dataset}_{args.activation_fun}_alpha{args.alpha}"
    else:
        params_str = f"{args.base_model}_{args.dataset}_{args.activation_fun}"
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

    def tanh(x: torch.tensor):
        y = (1 - torch.exp(-x)) / (1 + torch.exp(-x))
        return y

    def tanh_2(x: torch.tensor):
        y = (1 - torch.exp(-x)) / (1 + torch.exp(-x)) * 0.5 * torch.pow(x, 2)
        return y

    def tanh_3(x: torch.tensor):
        y = (1 - torch.exp(-x)) / (1 + torch.exp(-x)) * 0.5 * torch.pow(x, 3)
        return y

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

    class Tanh2(nn.Module):
        def forward(self, input: Tensor) -> Tensor:
            return tanh_2(input)

    # nn.ReLU() = nn.ReLU()
    # nn.ReLU() = nn.Sigmoid()
    plot_span = 10
    if args.activation_fun == "Sigmoid3":
        # y = 1 / (1 + torch.exp(-x)) * args.alpha * torch.pow(x, 3)
        expr = 1 / (1 + exp(-x)) * args.alpha * x**3
        display(expr)
        plot(expr, (x, -plot_span, plot_span))
    elif args.activation_fun == "Sigmoid4":
        # y = torch.pow(x, 2) * torch.exp(-x) / ((1 + torch.exp(-x)) ** 2) + args.alpha * x / (1 + torch.exp(-x))
        expr = x**2 * exp(-x) / ((1 + exp(-x)) ** 2) + args.alpha * x / (1 + exp(-x))
        display(expr)
        plot(expr, (x, -plot_span, plot_span))
    elif args.activation_fun == "Sigmoid5":
        # Sigmoid5参数可训练的Sigmoid4
        # y = torch.pow(x, 2) * torch.exp(-x) / ((1 + torch.exp(-x)) ** 2) + alpha * x / (1 + torch.exp(-x))
        expr = x**2 * exp(-x) / ((1 + exp(-x)) ** 2) + 1 * x / (1 + exp(-x))
        display(expr)
        plot(expr, (x, -plot_span, plot_span))
    elif args.activation_fun == "Sigmoid6":
        # y = 0.5 * torch.pow(x, 2) / (1 + torch.exp(-x))
        expr = 0.5 * x**2 / (1 + exp(-x))
        display(expr)
        plot(expr, (x, -plot_span, plot_span))
    if args.activation_fun in ["Sigmoid3", "Sigmoid4", "Sigmoid5", "Sigmoid6"]:
        n = 2
        for i in range(n):
            expr = diff(expr)
            display("%s阶导数" % (i + 1), expr)
            # for val in point_arr:
            #     print(val, '\t-->', expr.subs(x, val))
            plot(expr, (x, -plot_span, plot_span))

    image_size = 224

    if args.dataset == "CIFAR100":
        normalize = transforms.Normalize(
            mean=[0.4914, 0.4822, 0.4465],
            std=[0.2023, 0.1994, 0.2010],
        )
        train_transforms = transforms.Compose(
            [
                # transforms.ToPILImage(),
                transforms.Resize((image_size, image_size)),
                transforms.RandomRotation(15),
                transforms.RandomCrop(image_size, padding=4),
                # transforms.RandomResizedCrop(image_size),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
            ]
        )
        test_transforms = transforms.Compose(
            [
                # transforms.ToPILImage(),
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                normalize,
            ]
        )
        train_dataset = datasets.CIFAR100("../data", train=True, download=True, transform=train_transforms)
        test_dataset = datasets.CIFAR100("../data", train=False, download=True, transform=test_transforms)
    elif args.dataset == "Food101":
        # ref: https://github.com/Prakhar998/food-101
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        train_transforms = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomRotation(15),
                transforms.RandomCrop(image_size, padding=4),
                # transforms.RandomResizedCrop(image_size),
                transforms.RandomHorizontalFlip(),
                # ImageNetPolicy(),
                transforms.ToTensor(),
                normalize,
            ]
        )
        test_transforms = transforms.Compose(
            [
                # transforms.ToPILImage(),
                transforms.Resize((image_size, image_size)),
                # transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                normalize,
            ]
        )
        train_dataset = datasets.Food101("../data", split="train", download=True, transform=train_transforms)
        test_dataset = datasets.Food101("../data", split="test", download=True, transform=test_transforms)
    elif args.dataset == "Flowers102":
        # ref: https://pytorch.org/vision/stable/generated/torchvision.datasets.Flowers102.html#torchvision.datasets.Flowers102
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        train_transforms = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomRotation(15),
                transforms.RandomCrop(image_size, padding=4),
                # transforms.RandomResizedCrop(image_size),
                transforms.RandomHorizontalFlip(),
                # ImageNetPolicy(),
                transforms.ToTensor(),
                normalize,
            ]
        )
        test_transforms = transforms.Compose(
            [
                # transforms.ToPILImage(),
                transforms.Resize((image_size, image_size)),
                # transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                normalize,
            ]
        )
        train_dataset = datasets.Flowers102("../data", split="train", download=True, transform=train_transforms)
        test_dataset = datasets.Flowers102("../data", split="test", download=True, transform=test_transforms)
    train_sampler = SubsetRandomSampler(list(range(len(train_dataset))))
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, sampler=train_sampler, num_workers=10)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=args.batch_size, num_workers=10)
    num_classes = len(train_dataset.classes)
    print("num_classes:", num_classes)

    # model = VGG16(num_classes).to(device)
    if args.base_model == "vgg16":
        model = vgg16()
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    elif args.base_model == "resnet34":
        model = resnet34()
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        a = 10
    # elif args.base_model == 'inception_v3':
    #     model = inception_v3()
    #     in_features = model.fc.in_features
    #     model.fc = nn.Linear(in_features, num_classes)
    #     a = 10
    elif args.base_model == "mobilenet_v2":
        model = mobilenet_v2()
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        a = 10
    elif args.base_model == "densenet121":
        model = densenet121()
        in_features = model.classifier.in_features
        model.classifier = nn.Sequential(nn.Linear(in_features, num_classes))
        a = 10

    def get_activation_fun(activation_fun_name):
        if activation_fun_name == "ReLU":
            activation_fun = torch.nn.ReLU()
        elif activation_fun_name == "LeakyReLU":
            activation_fun = torch.nn.LeakyReLU()
        elif activation_fun_name == "ELU":
            activation_fun = torch.nn.ELU()
        elif activation_fun_name == "GELU":
            activation_fun = torch.nn.GELU()
        elif activation_fun_name == "PReLU":
            activation_fun = torch.nn.PReLU()
        elif activation_fun_name == "Sigmoid":
            activation_fun = torch.nn.Sigmoid()
        elif activation_fun_name == "Sigmoid2":
            activation_fun = Sigmoid2()
        elif activation_fun_name == "Sigmoid3":
            activation_fun = Sigmoid3()
        elif activation_fun_name == "Sigmoid4":
            activation_fun = Sigmoid4()
        elif activation_fun_name == "Sigmoid5":
            activation_fun = Sigmoid5()
        elif activation_fun_name == "Sigmoid6":
            activation_fun = Sigmoid6()
        elif activation_fun_name == "Tanh":
            activation_fun = torch.nn.Tanh()
        elif activation_fun_name == "Tanh2":
            activation_fun = Tanh2()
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

    if args.activation_fun != "None":
        replace_activation_fun(model, "model", args.activation_fun)

    # model = model.to('cpu')
    # summary(model, input_size=(3, image_size, image_size), batch_size=args.batch_size, device='cpu')
    # summary(model, input_size=(args.batch_size, 3, image_size, image_size), depth=10)
    summary(model, input_size=(args.batch_size, *train_dataset[0][0].shape), depth=10)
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
        if test_acc >= best_acc:
            best_acc = test_acc
            print(f"Get new best_acc={best_acc:.4f}!")
            if args.save_model:
                model_file = os.path.join(model_folder, f"{run_name}.pt")
                torch.save(model, model_file)
                print("Saved model:", model_file)
        scheduler.step(test_acc)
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
    parser.add_argument("--dataset", type=str, default="CIFAR100", help="torch predefined dataset name")
    parser.add_argument("--base_model", type=str, default="vgg16", help="torch predefined model name")
    parser.add_argument("--time_str", type=str, default="", help="time_str token if run at jupyter")
    parser.add_argument("--save_model", action="store_true", help="Save model if has flag else not save, default not save model to file")
    # parser.add_argument("--dropout", type=float, default=0.5, help="dropout of model")

    parser.add_argument("--epochs", type=int, default=2, help="number of epochs to train (default: 100)")
    parser.add_argument("--batch_size", type=int, default=2, metavar="N", help="input batch size for training (default: 2)")
    parser.add_argument("--device", type=str, default="", help='device for GPU (default: "")')
    parser.add_argument("--lr", type=float, default=1e-3, help="lr of optimizer ")
    parser.add_argument("--min_lr", type=float, default=1e-6, help="min_lr of optimizer ")
    parser.add_argument("--lr_reduce_factor", type=float, default=0.5, help="lr_reduce_factor of scheduler")
    parser.add_argument("--lr_schedule_patience", type=float, default=10, help="lr_schedule_patience of scheduler")
    args = parser.parse_args()
    main(args)
