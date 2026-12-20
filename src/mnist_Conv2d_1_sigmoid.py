from __future__ import print_function
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.optim.lr_scheduler import StepLR


def sigmoid(x: torch.tensor):
    y = 1 / (1 + torch.exp(-x))
    return y


def sigmoid_2(x: torch.tensor):
    y = 1 / (1 + torch.exp(-x)) * torch.pow(x, 2)
    return y


def sigmoid_3(x: torch.tensor):
    y = 1 / (1 + torch.exp(-x)) * torch.pow(x, 3)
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


# activate_fun = F.sigmoid
# activate_fun = sigmoid
activate_fun = sigmoid_2
# activate_fun = sigmoid_3

# activate_fun = F.tanh
# activate_fun = tanh
# activate_fun = tanh_2
# activate_fun = tanh_3


class Net(nn.Module):
    def __init__(self, h_dim=16, pooling_size=2):
        super(Net, self).__init__()
        self.pooling_size = pooling_size
        self.image_size = int(28 / self.pooling_size)
        self.h_dim = h_dim
        self.conv1 = nn.Conv2d(1, self.h_dim, 3, 1, padding="same")
        self.conv2 = nn.Conv2d(self.h_dim, self.h_dim * 2, 3, 1, padding="same")
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(self.h_dim * 2 * self.image_size * self.image_size, 128)
        # self.fc1 = nn.Linear(64, 128)
        self.fc2 = nn.Linear(128, 10)
        # self.fc2 = nn.Linear(128, 10)
        self.batch_norm1 = nn.BatchNorm1d((self.h_dim * 2 * self.image_size * self.image_size))
        self.batch_norm2 = nn.BatchNorm1d((128))

    def forward(self, x):
        x = self.conv1(x)
        x = activate_fun(x)
        x = self.conv2(x)
        x = activate_fun(x)
        x = F.max_pool2d(x, self.pooling_size)
        # x = torch.mean(x, (-1, -2))
        x = torch.flatten(x, 1)
        x = self.batch_norm1(x)
        x = self.dropout1(x)
        x = self.fc1(x)
        x = activate_fun(x)
        x = self.batch_norm2(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        output = F.log_softmax(x, dim=1)
        return output


def train(args, model, device, train_loader, optimizer, epoch):
    model.train()
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = F.nll_loss(output, target)
        loss.backward()
        optimizer.step()
        if batch_idx % 100 == 0:
            print("Train Epoch: {}/{} [{}/{} ({:.0f}%)]\tLoss: {:.6f}".format(epoch, args.epochs, batch_idx * len(data), len(train_loader.dataset), 100.0 * batch_idx / len(train_loader), loss.item()))
            if args.dry_run:
                break


def test(model, device, test_loader):
    model.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += F.nll_loss(output, target, reduction="sum").item()  # sum up batch loss
            pred = output.argmax(dim=1, keepdim=True)  # get the index of the max log-probability
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_loader.dataset)
    acc = 100.0 * correct / len(test_loader.dataset)

    print("\nTest set: Average loss: {:.4f}, Accuracy: {}/{} ({:.2f}%)\n".format(test_loss, correct, len(test_loader.dataset), acc))
    return acc


def main():
    # Training settings
    parser = argparse.ArgumentParser(description="PyTorch MNIST Example")
    parser.add_argument("--batch-size", type=int, default=32, metavar="N", help="input batch size for training (default: 64)")
    parser.add_argument("--test-batch-size", type=int, default=1000, metavar="N", help="input batch size for testing (default: 1000)")
    parser.add_argument("--epochs", type=int, default=50, metavar="N", help="number of epochs to train (default: 14)")
    parser.add_argument("--tolerance", type=float, default=5, metavar="M", help="Max count of tolerance when acc decrease (default: 5)")
    parser.add_argument("--lr", type=float, default=1.0, metavar="LR", help="learning rate (default: 1.0)")
    parser.add_argument("--gamma", type=float, default=0.7, metavar="M", help="Learning rate step gamma (default: 0.7)")
    parser.add_argument("--no-cuda", action="store_true", default=False, help="disables CUDA training")
    parser.add_argument("--no-mps", action="store_true", default=False, help="disables macOS GPU training")
    parser.add_argument("--dry-run", action="store_true", default=False, help="quickly check a single pass")
    parser.add_argument("--seed", type=int, default=42, metavar="S", help="random seed (default: 42)")
    parser.add_argument("--log-interval", type=int, default=10, metavar="N", help="how many batches to wait before logging training status")
    parser.add_argument("--save-model", action="store_true", default=False, help="For Saving the current Model")

    args = parser.parse_args()
    print("args:", args)
    use_cuda = not args.no_cuda and torch.cuda.is_available()
    use_mps = not args.no_mps and torch.backends.mps.is_available()

    torch.manual_seed(args.seed)

    if use_cuda:
        device = torch.device("cuda")
    elif use_mps:
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    train_kwargs = {"batch_size": args.batch_size}
    test_kwargs = {"batch_size": args.test_batch_size}
    if use_cuda:
        cuda_kwargs = {"num_workers": 1, "pin_memory": True, "shuffle": True}
        train_kwargs.update(cuda_kwargs)
        test_kwargs.update(cuda_kwargs)

    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    dataset1 = datasets.MNIST("../data", train=True, download=True, transform=transform)
    dataset2 = datasets.MNIST("../data", train=False, transform=transform)
    train_loader = torch.utils.data.DataLoader(dataset1, **train_kwargs)
    test_loader = torch.utils.data.DataLoader(dataset2, **test_kwargs)

    model = Net().to(device)
    optimizer = optim.Adadelta(model.parameters(), lr=args.lr)

    scheduler = StepLR(optimizer, step_size=1, gamma=args.gamma)
    best_acc = 0
    tolerance_count = 0
    for epoch in range(1, args.epochs + 1):
        train(args, model, device, train_loader, optimizer, epoch)
        curr_acc = test(model, device, test_loader)
        if curr_acc < best_acc:
            tolerance_count += 1
            print("tolerance_count =", tolerance_count)
            if tolerance_count > args.tolerance:
                print("Early stop:", epoch)
                break
        else:
            tolerance_count = 0
            print(f"Get new best_acc={curr_acc}, clear tolerance_count to 0!")
            best_acc = curr_acc
        scheduler.step()
    print("finally best test acc: {:.2f}".format(best_acc))

    if args.save_model:
        torch.save(model.state_dict(), "mnist_cnn.pt")


if __name__ == "__main__":
    main()
