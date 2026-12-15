from pathlib import Path
import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import Dataset, DataLoader


def UT_HAR_dataset(root_dir):
    root_path = Path(root_dir)
    # 使用 pathlib 的 glob，自动适配跨平台路径
    data_list = list(root_path.glob('UT_HAR/data/*.csv'))
    label_list = list(root_path.glob('UT_HAR/label/*.csv'))
    
    WiFi_data = {}
    for data_path in data_list:
        data_name = data_path.stem  # .stem 获取不带后缀的文件名，替代了 split 和 replace
        with open(data_path, 'rb') as f:
            data = np.load(f)
            data = data.reshape(len(data), 1, 250, 90)
            data_norm = (data - np.min(data)) / (np.max(data) - np.min(data))
        WiFi_data[data_name] = torch.Tensor(data_norm)
        
    for label_path in label_list:
        label_name = label_path.stem
        with open(label_path, 'rb') as f:
            label = np.load(f)
        WiFi_data[label_name] = torch.Tensor(label)
        
    return WiFi_data


class CSI_Dataset(Dataset):
    """CSI dataset."""

    def __init__(self, root_dir, modal='CSIamp', transform=None, few_shot=False, k=5, single_trace=True):
        self.root_dir = root_dir
        self.modal = modal
        self.transform = transform
        
        root_path = Path(root_dir)
        self.data_list = sorted(list(root_path.glob('*/*.mat')))
        self.folder = sorted([p for p in root_path.iterdir() if p.is_dir()])
        
        # 用 folder.name 代替原先的 split('/')[-2]，跨平台安全
        self.category = {folder.name: i for i, folder in enumerate(self.folder)}

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
            
        sample_path = self.data_list[idx]
        # sample_path.parent.name 获取父目录名称（即类别名）
        y = self.category[sample_path.parent.name]
        
        # sio.loadmat 在 Windows 下通常接受字符串路径，将 Path 转为 str
        x = sio.loadmat(str(sample_path))[self.modal]
        
        # normalize
        x = (x - 42.3199) / 4.9802
        
        # sampling: 2000 -> 500
        x = x[:, ::4]
        x = x.reshape(3, 114, 500)
        
        if self.transform:
            x = self.transform(x)
            
        x = torch.FloatTensor(x)

        return x, y


class Widar_Dataset(Dataset):
    def __init__(self, root_dir):
        self.root_dir = root_dir
        root_path = Path(root_dir)
        self.data_list = sorted(list(root_path.glob('*/*.csv')))
        self.folder = sorted([p for p in root_path.iterdir() if p.is_dir()])
        self.category = {folder.name: i for i, folder in enumerate(self.folder)}
        
    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
            
        sample_path = self.data_list[idx]
        y = self.category[sample_path.parent.name]
        
        x = np.genfromtxt(str(sample_path), delimiter=',')
        
        # normalize
        x = (x - 0.0025) / 0.0119
        
        # reshape: 22,400 -> 22,20,20
        x = x.reshape(22, 20, 20)
        x = torch.FloatTensor(x)

        return x, y