import torch.autograd.functional
from torch.func import jacrev
from omegaconf import DictConfig, OmegaConf
from vision_sls.perception_utils.losses import *
from vision_sls.perception_utils.networks import *
from vision_sls.perception_utils.datasets import *
from vision_sls.perception_utils.utils import *
from vision_sls.perception_utils.train import train_network
# import hydra
import os

base_path = os.path.dirname(__file__)
# mass, grav, length, damp = 1., 9.81, 5., 0.1
# mgl = mass * grav / length
# nx, nu, ny = 4, 2, 3
def dyn_x(x):
    """TurtleBot at constant speeds: x is the pose, the forward speed and the yaw rate."""
    return torch.hstack([x[:,3:4] * torch.cos(x[:,2:3]),
                      x[:,3:4] * torch.sin(x[:,2:3]),
                      x[:,4:5],
                      torch.zeros_like(x[:,3:5])])

def sample_speeds(x):
    """Append random speeds to the poses, within the limits of the Turtlebot model: the dataset only has poses."""
    low, high = torch.tensor([-0.2, -1.], device=x.device), torch.tensor([0.4, 1.], device=x.device)
    return torch.hstack([x, low + (high - low) * torch.rand(x.shape[0], 2, device=x.device)])

def jacobian(func, x):
    """Of each row of func(x) with respect to the same row of x: [batch, outputs, inputs]."""
    return jacrev(lambda x: func(x).sum(dim=0))(x).transpose(0, 1)

def loss_gramian(net, x):
    """
    Observability of the pose from the measurement and its first two time derivatives: minus the smallest singular value
    of the observability matrix, at most 1, averaged over the states x (pose, forward speed, yaw rate).
    """
    C_norm = net.C / net.C.norm(dim=1, keepdim=True)
    C_norm = torch.hstack([C_norm, torch.zeros(C_norm.shape[0], 2, device=x.device)])  # the images do not show the speeds
    O1 = C_norm[None,:].repeat(x.shape[0], 1, 1)
    def O2_func(x):
        return (O1 @ dyn_x(x)[:,:,None]).reshape(x.shape[0], -1)

    # O2 = torch.einsum("bibj->bij", torch.autograd.functional.jacobian(O2_func, x))
    O2 = jacobian(O2_func, x)

    def O3_func(x):
        return (jacobian(O2_func, x) @ dyn_x(x)[:,:,None]).reshape(x.shape[0], -1)  # O2 depends on x too
    # O3 = torch.einsum("bibj->bij", torch.autograd.functional.jacobian(O3_func, x))
    O3 = jacobian(O3_func, x)

    O_gram = torch.cat([O1, O2, O3], dim=1)[:, :, :3]  # the pose
    S = torch.linalg.svdvals(O_gram)
    loss_gram = -(S.min(dim=1)[0].clamp(max=1.)).mean()

    return loss_gram

def loss_uni(net, z_dino, x, params=None, epoch=None):
    y_red_pred = net(z_dino)
    # y_red_pred = y_red_pred / y_red_pred.norm(dim = 1, keepdim = True)
    C_norm = net.C / net.C.norm(dim=1, keepdim=True)
    loss = ((C_norm @ x.T).T - y_red_pred).norm(dim = 1).mean() # + 0.00*torch.norm(C_norm, p=1)
    weight = params.losses.get("weight_observability", 0.) if params is not None else 0.
    if weight > 0:
        loss = loss + weight * loss_gramian(net, sample_speeds(x))

    return loss

def main():
    params = OmegaConf.load("config/learn_model.yaml")
    if torch.cuda.is_available() and params.device == 'cuda':
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    # load dataset
    data = CustomDataset(os.path.join(base_path, params.dataset.load_filename),
                         None,#os.path.join(base_path, params.dataset.load_dino_filename),
                         device, params.model.z_dim)
    # data.data_x = torch.hstack([data.data_x, torch.randn(data.data_x.shape[0], 1).to(data.data_x.device)])
    
    data.data_x = data.data_x.to(device).float()
    data.data_z = data.data_z.to(device).float()
    # generate model
    model = SupervisedDinoObservability(params.model).to(device)
    # checkpoint = torch.load(os.path.join(base_path, params.train.load_ckpt), map_location=device)
    # model.load_state_dict(checkpoint)
    # define loss function
    loss_fn = loss_uni
    # run train loop
    train_network(model, loss_fn, data, params)

if __name__ == '__main__':
    main()
