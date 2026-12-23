import os

import torch.autograd.functional
from omegaconf import OmegaConf
from torch.func import jacrev

from vision_sls.perception_utils.datasets import CustomDataset
from vision_sls.perception_utils.networks import SupervisedDinoObservability
from vision_sls.perception_utils.train import train_network

base_path = os.path.dirname(__file__)
def dyn_x(x):
    return torch.hstack([x[:,3:4] * torch.cos(x[:,2:3]),
                      x[:,3:4] * torch.sin(x[:,2:3]),
                      x[:,4:5]])

def loss_gramian(net, x):
    C_norm = net.C / net.C.norm(dim=1, keepdim=True)
    O1 = C_norm[None,:].repeat(x.shape[0], 1, 1)
    def O2_func(x):
        return (O1 @ dyn_x(x)[:,:,None]).reshape(x.shape[0], -1)

    O2 = torch.einsum("bibj->bij", jacrev(O2_func)(x))

    def O3_func(x):
        return (O2 @ dyn_x(x)[:,:,None]).reshape(x.shape[0], -1)
    O3 = torch.einsum("bibj->bij", jacrev(O3_func)(x))

    O_gram = torch.cat([O1, O2, O3], dim=1)
    U, S, Vh = torch.linalg.svd(O_gram, full_matrices=True)
    loss_gram = -(S.abs().min(dim=1)[0].clamp(max=1.)).mean()

    return loss_gram

def loss_uni(net, z_dino, x, params=None, epoch=None):
    y_red_pred = net(z_dino)
    C_norm = net.C / net.C.norm(dim=1, keepdim=True)
    loss = ((C_norm @ x.T).T - y_red_pred).norm(dim = 1).mean()

    return loss

def main():
    params = OmegaConf.load("config/learn_model.yaml")
    if torch.cuda.is_available() and params.device == 'cuda':
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    # load dataset
    data = CustomDataset(os.path.join(base_path, params.dataset.load_filename),
                         None,
                         device, params.model.z_dim)
    
    data.data_x = data.data_x.to(device).float()
    data.data_z = data.data_z.to(device).float()
    # generate model
    model = SupervisedDinoObservability(params.model).to(device)
    # define loss function
    loss_fn = loss_uni
    # run train loop
    train_network(model, loss_fn, data, params)

if __name__ == '__main__':
    main()
