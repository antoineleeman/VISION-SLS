import os

import cvxpy as cp
import matplotlib.pyplot as plt
import numpy as np
import pydrake.symbolic as sym
import scipy.io as sio
import torch
from omegaconf import OmegaConf
from pydrake.all import Variables
from pydrake.solvers import MathematicalProgram

from vision_sls.perception_utils.datasets import CustomDataset, CustomDatasetDinoErr
from vision_sls.perception_utils.networks import SupervisedDinoObservability
from vision_sls.perception_utils.utils import dcn

base_path = os.path.dirname(__file__)

def visualize_fit(load_path):
    load_path_orig = load_path
    load_path = os.path.join(base_path, load_path)
    loaded = np.load(os.path.join(base_path, load_path),
                     allow_pickle=True)
    loaded_data = np.load(os.path.join(base_path, "../../data/checkpoints/unicycle/unicycle_observability_bound_ppoly_data.npz"),
                     allow_pickle=True)
    theta_val, theta_bias_val, degree = loaded['theta_poly'][:, None], loaded['theta_bias'][0], loaded['degree']
    data_x, mons_val = loaded_data['data_x'], loaded_data['mons_val']


    fit_vals = (theta_val[:, None].T @ mons_val).clip(min=theta_bias_val)


    plt.figure(), plt.scatter(data_x[:, 0], data_x[:, 1], c=fit_vals), plt.colorbar()
    plt.title('theta_bias = ' + str(theta_bias_val) + ', degree = ' + str(degree))
    plt.xlabel(load_path_orig)
    plt.savefig(load_path + '.png')
    sio.savemat(load_path + '.mat', {'theta_val': theta_val, 'theta_bias_val': theta_bias_val, 'degree': degree,
                                     'fit_vals': fit_vals, 'data_x': data_x, 'mons_val': mons_val})
    
def bound_problem(mons_val, data_error, keep, bias_max, relax_poly=True):
    """Smallest bound max(theta @ monomials, theta_bias) on the errors, as a mixed-integer program.

    :param mons_val: value of each monomial at each sample, [monomials, samples]
    :param data_error: error of the network at each sample
    :param keep: z marks the samples bounded by theta_bias; this fraction of them must be below the bound, q marks the rest
    :param bias_max: largest theta_bias
    :param relax_poly: whether q also exempts a sample from the polynomial
    :return: problem, theta, theta_bias, z, q
    """
    N = len(data_error)
    M = big_m(data_error)
    theta, theta_bias = cp.Variable(len(mons_val)), cp.Variable()
    z_var, q_var = cp.Variable(N, boolean=True), cp.Variable(N, boolean=True)
    pred = theta @ mons_val
    excluded = (1.0 - keep) * cp.sum(z_var)
    constraints = [pred >= (data_error - M * z_var - M * q_var if relax_poly else data_error - M * z_var),
                   theta_bias * np.ones(N) >= data_error - M * (1.0 - z_var) - M * q_var,
                   cp.sum(q_var) == excluded if relax_poly else cp.sum(q_var) <= excluded,
                   theta_bias >= 0, theta_bias <= bias_max, theta >= -0.5, theta <= 0.5]
    objective = cp.Minimize(cp.sum(pred) + N * 5. * theta_bias)
    return cp.Problem(objective, constraints), theta, theta_bias, z_var, q_var


def big_m(data_error):
    """Larger than each error: relaxes a constraint."""
    return 1.001 * data_error.max()


def main():
    params = OmegaConf.load("config/learn_model_error_observability.yaml")
    save_path = os.path.join(base_path, "checkpoints/turtlebot_error_bound")
    # load data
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
    # Load prediction model
    model = SupervisedDinoObservability(params.model).to(device)
    checkpoint = torch.load(os.path.join(base_path, params.train.load_ckpt), map_location=device)
    model.load_state_dict(checkpoint)
    # Evaluate errors
    C_norm = model.C / model.C.norm(dim=1, keepdim=True)
    print(C_norm)

    error = torch.abs(model(data.data_z) - (C_norm @ data.data_x.T).T)
    data_error = dcn(error)
    print(np.sum(data_error[:,0] > 0.05))
    print(np.sum(data_error[:,1] > 0.05))
    print(np.sum(data_error[:,2] > 0.05))

    error = torch.abs(model(data.data_z) - (C_norm @ data.data_x.T).T).max(dim=1)[0].to(device)[:, None]
    data_err = CustomDatasetDinoErr(os.path.join(base_path, params.dataset.load_filename), error, device, params.model.z_dim)
    data_err.data_x = data_err.data_x.to(device).float()[:, :params.model.x_dim_error]
    data_err.data_err = data_err.data_err.detach().to(device).float().reshape(data_err.data_err.shape[0], 1)
    data_error = dcn(error)
    data_x = dcn(data_err.data_x)
    data_error = data_error.reshape(-1)
    inds_keep = np.random.choice(np.arange(data_x.shape[0]), 500, replace=False)
    inds_not_keep = np.setdiff1d(np.arange(data_x.shape[0]), inds_keep)
    data_x_eval, data_error_eval = data_x[inds_not_keep], data_error[inds_not_keep]
    data_x, data_error = data_x[inds_keep], data_error[inds_keep]

    # form optimization problem
    # define variables
    degrees = [3, 4]
    THRESH_KEEPS = [0.9, 0.95, 0.97]
    THETA_BIAS_MAXS = [0.02, 0.04, 0.06, 0.08]
    nx = 3
    for degree in degrees:
        for THRESH_KEEP in THRESH_KEEPS:
            for THETA_BIAS_MAX in THETA_BIAS_MAXS:
                print("--"*10)
                print(f"degree: {degree}, thres_keep: {THRESH_KEEP:.2f}, thres_bias_max: {THETA_BIAS_MAX:.2f} ")

                prog = MathematicalProgram()
                x = sym.MakeVectorContinuousVariable(nx, "x")
                V = prog.NewFreePolynomial(Variables(x), degree)
                mons = list(V.monomial_to_coefficient_map().keys())

                mons_val = []
                for i in range(len(mons)):
                    mons_val.append(mons[i].Evaluate(x, data_x.T))
                mons_val = np.array(mons_val)

                prob, theta, theta_bias, z_var, q_var = bound_problem(mons_val, data_error, THRESH_KEEP, THETA_BIAS_MAX)
                prob.solve(solver=cp.MOSEK, mosek_params={"MSK_DPAR_MIO_MAX_TIME": 120})

                if theta.value is None:
                    continue
                
                obj_val = prob.value
                theta_val = np.array(theta.value)
                theta_bias_val = theta_bias.value
                z_val = z_var.value
                q_val = q_var.value

                pred_val = np.maximum(theta_val @ mons_val, theta_bias_val)
                print(f"objective {obj_val:.3f} with {np.sum(pred_val < data_error)} preds smaller than actual error")

                mons_eval = []
                for i in range(len(mons)):
                    mons_eval.append(mons[i].Evaluate(x, data_x_eval.T))
                mons_eval = np.array(mons_eval)
                print(f"eval: {np.sum(np.maximum(theta_val @ mons_eval, theta_bias_val) < data_error_eval)} preds smaller than actual error")

                theta_val, theta_bias_val, degree, nx, z_val, q_val, M = \
                    theta_val.astype('float64'), theta_bias_val.astype('float64'), degree, nx, z_val.astype('float64'), \
                        q_val.astype('float64'), big_m(data_error)
                save_path_curr = save_path + str(degree) + '_' + str(THRESH_KEEP) + '_' + str(THETA_BIAS_MAX) + '.npz'
                np.savez(save_path_curr, theta_poly=theta_val, theta_bias=theta_bias_val, degree=degree, nx=nx, z_val=z_val, q_val=q_val,
                         M=M)

if __name__ == '__main__':
    main()
