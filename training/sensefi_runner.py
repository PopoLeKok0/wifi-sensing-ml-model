import argparse
import random
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.sensefi.NTU_Fi_model import (
    NTU_Fi_BiLSTM,
    NTU_Fi_CNN_GRU,
    NTU_Fi_GRU,
    NTU_Fi_LSTM,
    NTU_Fi_LeNet,
    NTU_Fi_MLP,
    NTU_Fi_RNN,
    NTU_Fi_ResNet18,
    NTU_Fi_ResNet50,
    NTU_Fi_ResNet101,
    NTU_Fi_ViT,
)
from models.sensefi.UT_HAR_model import (
    UT_HAR_BiLSTM,
    UT_HAR_CNN_GRU,
    UT_HAR_GRU,
    UT_HAR_LSTM,
    UT_HAR_LeNet,
    UT_HAR_MLP,
    UT_HAR_RNN,
    UT_HAR_ResNet18,
    UT_HAR_ResNet50,
    UT_HAR_ResNet101,
    UT_HAR_ViT,
)
from models.sensefi.self_supervised_model import (
    BiLSTM_Parrallel,
    CNN_GRU_Parrallel,
    CNN_Parrallel,
    GRU_Parrallel,
    LSTM_Parrallel,
    MLP_Parrallel,
    RNN_Parrallel,
    ResNet18_Parrallel,
    ResNet50_Parrallel,
    ResNet101_Parrallel,
    ViT_Parrallel,
)
from models.sensefi.widar_model import (
    Widar_BiLSTM,
    Widar_CNN_GRU,
    Widar_GRU,
    Widar_LSTM,
    Widar_LeNet,
    Widar_MLP,
    Widar_RNN,
    Widar_ResNet18,
    Widar_ResNet50,
    Widar_ResNet101,
    Widar_ViT,
)
from preprocessing.sensefi_dataset import CSI_Dataset, UT_HAR_dataset, Widar_Dataset


def load_data_n_model(dataset_name, model_name, root):
    classes = {'UT_HAR_data': 7, 'NTU-Fi-HumanID': 14, 'NTU-Fi_HAR': 6, 'Widar': 22}
    if dataset_name == 'UT_HAR_data':
        data = UT_HAR_dataset(root)
        train_set = torch.utils.data.TensorDataset(data['X_train'], data['y_train'])
        test_set = torch.utils.data.TensorDataset(
            torch.cat((data['X_val'], data['X_test']), 0),
            torch.cat((data['y_val'], data['y_test']), 0),
        )
        train_loader = torch.utils.data.DataLoader(train_set, batch_size=64, shuffle=True, drop_last=True)
        test_loader = torch.utils.data.DataLoader(test_set, batch_size=256, shuffle=False)
        model_map = {
            'MLP': (UT_HAR_MLP, 200),
            'LeNet': (UT_HAR_LeNet, 200),
            'ResNet18': (UT_HAR_ResNet18, 200),
            'ResNet50': (UT_HAR_ResNet50, 200),
            'ResNet101': (UT_HAR_ResNet101, 200),
            'RNN': (UT_HAR_RNN, 3000),
            'GRU': (UT_HAR_GRU, 200),
            'LSTM': (UT_HAR_LSTM, 200),
            'BiLSTM': (UT_HAR_BiLSTM, 200),
            'CNN+GRU': (UT_HAR_CNN_GRU, 200),
            'ViT': (UT_HAR_ViT, 200),
        }
        cls, epochs = model_map[model_name]
        return train_loader, test_loader, cls(), epochs

    if dataset_name in ('NTU-Fi-HumanID', 'NTU-Fi_HAR'):
        num_classes = classes[dataset_name]
        if dataset_name == 'NTU-Fi-HumanID':
            train_sub, test_sub, default_ep = 'NTU-Fi-HumanID/test_amp/', 'NTU-Fi-HumanID/train_amp/', 50
        else:
            train_sub, test_sub, default_ep = 'NTU-Fi_HAR/train_amp/', 'NTU-Fi_HAR/test_amp/', 30
        train_loader = torch.utils.data.DataLoader(
            dataset=CSI_Dataset(str(Path(root) / train_sub)), batch_size=64, shuffle=True
        )
        test_loader = torch.utils.data.DataLoader(
            dataset=CSI_Dataset(str(Path(root) / test_sub)), batch_size=64, shuffle=False
        )
        model_map = {
            'MLP': (lambda: NTU_Fi_MLP(num_classes), default_ep),
            'LeNet': (lambda: NTU_Fi_LeNet(num_classes), default_ep),
            'ResNet18': (lambda: NTU_Fi_ResNet18(num_classes), default_ep),
            'ResNet50': (lambda: NTU_Fi_ResNet50(num_classes), default_ep),
            'ResNet101': (lambda: NTU_Fi_ResNet101(num_classes), default_ep),
            'RNN': (lambda: NTU_Fi_RNN(num_classes), 75 if dataset_name == 'NTU-Fi-HumanID' else 70),
            'GRU': (lambda: NTU_Fi_GRU(num_classes), default_ep),
            'LSTM': (lambda: NTU_Fi_LSTM(num_classes), default_ep),
            'BiLSTM': (lambda: NTU_Fi_BiLSTM(num_classes), default_ep),
            'CNN+GRU': (lambda: NTU_Fi_CNN_GRU(num_classes), 200 if dataset_name == 'NTU-Fi-HumanID' else 100),
            'ViT': (lambda: NTU_Fi_ViT(num_classes=num_classes), default_ep),
        }
        factory, epochs = model_map[model_name]
        return train_loader, test_loader, factory(), epochs

    if dataset_name == 'Widar':
        num_classes = classes['Widar']
        train_loader = torch.utils.data.DataLoader(
            dataset=Widar_Dataset(str(Path(root) / 'Widardata/train/')), batch_size=64, shuffle=True
        )
        test_loader = torch.utils.data.DataLoader(
            dataset=Widar_Dataset(str(Path(root) / 'Widardata/test/')), batch_size=128, shuffle=False
        )
        model_map = {
            'MLP': (lambda: Widar_MLP(num_classes), 30),
            'LeNet': (lambda: Widar_LeNet(num_classes), 100),
            'ResNet18': (lambda: Widar_ResNet18(num_classes), 100),
            'ResNet50': (lambda: Widar_ResNet50(num_classes), 100),
            'ResNet101': (lambda: Widar_ResNet101(num_classes), 100),
            'RNN': (lambda: Widar_RNN(num_classes), 500),
            'GRU': (lambda: Widar_GRU(num_classes), 200),
            'LSTM': (lambda: Widar_LSTM(num_classes), 200),
            'BiLSTM': (lambda: Widar_BiLSTM(num_classes), 200),
            'CNN+GRU': (lambda: Widar_CNN_GRU(num_classes), 200),
            'ViT': (lambda: Widar_ViT(num_classes=num_classes), 200),
        }
        factory, epochs = model_map[model_name]
        return train_loader, test_loader, factory(), epochs

    raise ValueError(f'Unsupported dataset: {dataset_name}')


def train_supervised(model, tensor_loader, num_epochs, learning_rate, criterion, device):
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        epoch_accuracy = 0.0
        for inputs, labels in tensor_loader:
            inputs = inputs.to(device)
            labels = labels.long().to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * inputs.size(0)
            predict_y = torch.argmax(outputs, dim=1)
            epoch_accuracy += (predict_y == labels).sum().item() / labels.size(0)
        print(
            f'Epoch:{epoch + 1}, Accuracy:{epoch_accuracy / len(tensor_loader):.4f}, '
            f'Loss:{epoch_loss / len(tensor_loader.dataset):.9f}'
        )


def test_supervised(model, tensor_loader, criterion, device):
    model.eval()
    test_acc = 0.0
    test_loss = 0.0
    with torch.no_grad():
        for inputs, labels in tensor_loader:
            inputs = inputs.to(device)
            labels = labels.long().to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            predict_y = torch.argmax(outputs, dim=1)
            test_acc += (predict_y == labels).sum().item() / labels.size(0)
            test_loss += loss.item() * inputs.size(0)
    print(
        f'validation accuracy:{test_acc / len(tensor_loader):.4f}, '
        f'loss:{test_loss / len(tensor_loader.dataset):.5f}'
    )


def gaussian_noise(csi, epsilon):
    noise = torch.normal(1.0, 2.0, size=csi.shape, device=csi.device)
    return csi + epsilon * noise


def main(argv=None):
    parser = argparse.ArgumentParser('SenseFi Wi-Fi CSI Benchmark')
    parser.add_argument('--root', default='data')
    parser.add_argument('--dataset', choices=['UT_HAR_data', 'NTU-Fi-HumanID', 'NTU-Fi_HAR', 'Widar'], required=True)
    parser.add_argument(
        '--model',
        choices=['MLP', 'LeNet', 'ResNet18', 'ResNet50', 'ResNet101', 'RNN', 'GRU', 'LSTM', 'BiLSTM', 'CNN+GRU', 'ViT'],
        required=True,
    )
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--lr', type=float, default=1e-3)
    args = parser.parse_args(argv)

    train_loader, test_loader, model, default_epochs = load_data_n_model(args.dataset, args.model, args.root)
    criterion = nn.CrossEntropyLoss()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    epochs = args.epochs if args.epochs is not None else default_epochs
    train_supervised(model, train_loader, epochs, args.lr, criterion, device)
    test_supervised(model, test_loader, criterion, device)


if __name__ == '__main__':
    main()