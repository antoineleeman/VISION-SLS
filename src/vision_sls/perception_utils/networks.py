import torch
from torch import nn
from vision_sls.perception_utils.utils import *


torch.set_default_dtype(torch.float32)
# torch.manual_seed(0)

def FFNetwork(input, output, intermediate_layers, sigmoid=False, constant_f=False, constant_B=False, activation=None):
    """
    :param input: input dimension of network (nx x nu)
    :param output: output dimension of network (nx)
    :param intermediate_layers: number of hidden layers
    :param sigmoid: if you want to put a sigmoid on the output
    :param constant_f: if f(x) is a constant vector in R^{nx}
    :param constant_B: if B(x) is a constant matrix in R^{nx x nu}
    :param activation: if you have custom activation functions; else, default to ReLU
    :return: custom network
    """
    linears = []
    if constant_f:
        return torch.nn.Parameter(torch.rand(output, output).float())
    if constant_B:
        dim_z = input
        dim_u = int(output / input)
        if dim_z == dim_u:
            return torch.nn.Parameter(torch.eye(int(torch.sqrt(output))).float())
        else:
            return torch.nn.Parameter(torch.cat([torch.zeros(dim_z-dim_u, dim_u), 0.75*torch.eye(dim_u)], dim=0).float())
    for i in range(len(intermediate_layers) + 1):
        if i == 0:
            linears.append(torch.nn.Linear(input, intermediate_layers[i]).float())
            if activation is not None:
                linears.append(activation)
            else:
                linears.append(torch.nn.ReLU())
        elif i == len(intermediate_layers):
            linears.append(torch.nn.Linear(intermediate_layers[i - 1], output).float())
        else:
            linears.append(torch.nn.Linear(intermediate_layers[i - 1], intermediate_layers[i]).float())
            if activation is not None:
                linears.append(activation)
            else:
                linears.append(torch.nn.ReLU())
    if sigmoid:
        linears.append(torch.nn.Sigmoid())
    return torch.nn.Sequential(*linears)

GELU = {"approximate": "tanh"}


def mlp(sizes, activation="GELU", last=None, first=None):
    """
    Linear layers with an activation between them.
    :param sizes: of the input, of each hidden layer and of the output
    :param activation: name of a class of torch.nn, such as GELU, Mish, Tanh or ReLU
    :param last: the same after the output, None for a linear output
    :param first: the same after the first layer, if not as the others
    """
    def make(name):
        return nn.GELU(**GELU) if name == "GELU" else getattr(nn, name)()

    layers = []
    for i, (before, after) in enumerate(zip(sizes[:-1], sizes[1:])):
        name = last if i == len(sizes) - 2 else first if first is not None and i == 0 else activation
        layers += [nn.Linear(before, after)] + ([make(name)] if name is not None else [])
    return nn.Sequential(*layers)


def head(params, inputs, hidden, outputs):
    """An mlp whose hidden sizes, activation and output activation the model section of the configuration can change, with
    the entries hidden, activation and output_activation."""
    return mlp([inputs, *(params.get("hidden") or hidden), outputs], params.get("activation") or "GELU",
               params.get("output_activation") or None)


def image_mlp(size, channels, latent, reduced, encoder, decoder, activation="ReLU"):
    """Encoder and decoder of square images of size x size pixels, without convolutions.
    :param channels: number of images that the encoder sees at once; the decoder returns the pixels of one
    :param latent: size of the output of the encoder
    :param reduced: size of the input of the decoder
    :param encoder: sizes of its hidden layers, the same for decoder
    """
    pixels = size * size
    return (nn.Sequential(Flatten(), *mlp([channels * pixels, *encoder, latent], activation)),
            mlp([reduced, *decoder, pixels], activation, last="Sigmoid"))


def image_convolutions(size, channels, latent, layer_norm=False):
    """Encoder of images of 16, 24 or 48 pixels squared, with convolutions."""
    kernel, count = {16: (6, 1), 24: (6, 2), 48: (5, 2)}[size]
    layers = []
    for i in range(count):
        size = (size - kernel) // 2 + 1
        layers += [nn.Conv2d(in_channels=channels if i == 0 else 4, out_channels=4, kernel_size=kernel, stride=2)]
        layers += [nn.LayerNorm((4, size, size))] if layer_norm else []
        layers += [nn.Mish()]
    return nn.Sequential(*layers, Flatten(), *mlp([4 * size * size, 128, latent], "Mish"))


def two_image_networks(params, latent):
    """Encoder of two images and decoder of one. The configuration can set image_size (24 by default), convolutions (true by
    default; false for linear layers only, for any size) and layer_norm."""
    size, convolutions = params.get("image_size") or 24, params.get("convolutions")
    if convolutions is not None and not convolutions:
        return image_mlp(size, 2, latent, params.y_red_dim, [1024, 512], [1024, 1024])
    encoder = image_convolutions(size, 2, latent, bool(params.get("layer_norm")))
    if size == 16:
        return encoder, nn.Sequential(*mlp([params.y_red_dim, 1024, 1024, 256], "ReLU"), View((-1, 1, 16, 16)), nn.Sigmoid())
    if size == 48:
        return encoder, mlp([params.y_red_dim, 9*16, 1024, 48*48], "Mish", last="Sigmoid")
    return encoder, nn.Sequential(nn.Linear(params.y_red_dim, 9*16),
        nn.Mish(),
        View((-1, 16, 3, 3)),
        nn.ConvTranspose2d(16, 16, (5, 5), stride=(3, 3)),
        nn.LayerNorm((16, 11, 11)),
        nn.Mish(),
        nn.ConvTranspose2d(16, 12, (3, 3), stride=(2, 2)),
        nn.LayerNorm((12, 23, 23)),
        nn.Mish(),
        nn.ConvTranspose2d(12, 1, (2, 2), stride=(1, 1)),
        Flatten(),
        nn.Sigmoid()
    )


class PolynomialNetwork(nn.Module):
    def __init__(self, input_dim, output_dim, degree, lim=1000., monomials=None, sc=False):
        super(PolynomialNetwork, self).__init__()
        z_str, z_out = gen_z_mon(input_dim, degree)
        self.z_str = z_str
        self.lim = lim
        self.sc = sc
        # Instantiate coefficients of monomials
        if z_str == '[]':
            self.coeffs = nn.Parameter(torch.randn(output_dim, 1))
        else:
            self.coeffs = nn.Parameter(torch.randn(output_dim, len(z_out)))
    def forward(self, x):
        if len(eval(self.z_str)) == 0:
            if self.sc:
                return (torch.vstack([torch.zeros(2,1).to(self.coeffs.device),
                                      self.coeffs[2:].clamp(min=-10, max=10)]) @ torch.ones((1,
                            x.shape[0])).to(x.device)).T.clamp(min=-self.lim, max=self.lim)
            else:
                return (self.coeffs.clamp(min=-10,max=10) @ torch.ones((1,
                                  x.shape[0])).to(x.device)).T.clamp(min=-self.lim, max=self.lim)
        else:
            return (self.coeffs.clamp(min=-10,max=10) @ z_mon_eval(x, self.z_str)).T.clamp(min=-self.lim, max=self.lim)

class PolynomialNetwork_t(nn.Module):
    def __init__(self, input_dim, output_dim, degree, lim=1000., monomials=None, sc=False):
        super(PolynomialNetwork_t, self).__init__()
        z_str, z_out = gen_z_mon(input_dim, degree)
        z_str = '[x[:,0], x[:,1], x[:,2], x[:,0]*x[:,1], x[:,0]*x[:,2], x[:,1]*x[:,2]]'
        self.z_str = z_str
        self.lim = lim
        self.sc = sc
        # Instantiate coefficients of monomials
        if z_str == '[]':
            self.coeffs = nn.Parameter(torch.randn(output_dim, 1))
        else:
            # self.coeffs = nn.Parameter(torch.randn(output_dim, len(z_out)))
            self.coeffs = nn.Parameter(torch.randn(output_dim, 6))
    def forward(self, t, x):
        if len(eval(self.z_str)) == 0:
            if self.sc:
                return (torch.vstack([torch.zeros(2,1).to(self.coeffs.device),
                                      self.coeffs[2:].clamp(min=-10, max=10)]) @ torch.ones((1,
                            x.shape[0])).to(x.device)).T.clamp(min=-self.lim, max=self.lim)
            else:
                return (self.coeffs.clamp(min=-10,max=10) @ torch.ones((1,
                          x.shape[0])).to(x.device)).T.clamp(min=-self.lim, max=self.lim)
        else:
            if self.sc:
                return (torch.vstack([torch.tensor([[0., 0., 0., 0., 0., 1.],
                                                    [0., 0., 0., 0., -1., 0.]]).to(self.coeffs.device),
                                      self.coeffs[2:].clamp(min=-10, max=10)]) @ z_mon_eval(x.reshape(-1,x.shape[-1]),
                                             self.z_str)).T.clamp(min=-self.lim, max=self.lim).reshape(x.shape)
            else:
                return (self.coeffs.clamp(min=-10,max=10) @ z_mon_eval(x.reshape(-1,x.shape[-1]),
                                             self.z_str)).T.clamp(min=-self.lim, max=self.lim).reshape(x.shape)

class Flatten(nn.Module):
    def __init__(self):
        super(Flatten, self).__init__()

    def forward(self, x):
        return x.view(x.size(0), -1)

class View(nn.Module):
    def __init__(self, shape):
        super(View, self).__init__()
        self.shape = shape

    def forward(self, x):
        return x.view(*self.shape)

class Reconstruct(nn.Module):
    """
    Encoder, decoder, no dynamics
    """
    def __init__(self, z_dim):
        super(Reconstruct, self).__init__()
        x_channels = 1

        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels=x_channels, out_channels=4, kernel_size=6, stride=2),
            nn.ReLU(),
            nn.Conv2d(in_channels=4, out_channels=4, kernel_size=6, stride=2),
            nn.ReLU(),
            nn.Conv2d(in_channels=4, out_channels=8, kernel_size=6, stride=2),
            nn.ReLU(),
            Flatten(),
            nn.Linear(128, 512), nn.ReLU(), nn.Linear(512, z_dim), nn.Tanh()
        )
        self.decoder = nn.Sequential(nn.Linear(z_dim, 512),
            nn.ReLU(), nn.Linear(512, 128), nn.ReLU(),
            View((-1, 8, 4, 4)),
            nn.ConvTranspose2d(8, 4, 7, stride=2),
            nn.ReLU(),
            nn.ConvTranspose2d(4, 4, 6, stride=2),
            nn.ReLU(),
            nn.ConvTranspose2d(4, 1, 6, stride=2),
            nn.Sigmoid()
        )

    def encode(self, y):
        return self.encoder(y)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, y):
        z = self.encoder(y)
        return self.decoder(z), z

    def save_network_parameters(self, filename):
        torch.save(self.state_dict(), filename)

    def load_network_parameters(self, filename):
        self.load_state_dict(torch.load(filename))

class ContrastiveModel(nn.Module):
    """
    Encoder, dynamics
    """
    def __init__(self, params):
        super(ContrastiveModel, self).__init__()
        x_channels = 1

        # 64x64 architecture
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels=x_channels, out_channels=4, kernel_size=6, stride=2),
            nn.ReLU(),
            nn.Conv2d(in_channels=4, out_channels=4, kernel_size=6, stride=2),
            nn.ReLU(),
            nn.Conv2d(in_channels=4, out_channels=8, kernel_size=6, stride=2),
            nn.ReLU(),
            Flatten(),
            nn.Linear(128, 512), nn.ReLU(), nn.Linear(512, params.y_red_dim), nn.Tanh()
        )
        self.decoder = nn.Sequential(nn.Linear(params.y_red_dim, 512),
             nn.ReLU(), nn.Linear(512, 128), nn.ReLU(),
             View((-1, 8, 4, 4)),
             nn.ConvTranspose2d(8, 4, 7, stride=2),
             nn.ReLU(),
             nn.ConvTranspose2d(4, 4, 6, stride=2),
             nn.ReLU(),
             nn.ConvTranspose2d(4, 1, 6, stride=2),
             nn.Sigmoid()
        )
        if params.get("image_size"):  # linear layers only, for images of this size
            self.encoder, self.decoder = image_mlp(params.image_size, x_channels, params.y_red_dim, params.y_red_dim, [512], [512])

        self.f = PolynomialNetwork(params.z_dim, params.z_dim, params.f_degree, lim=params.lim)
        self.g = PolynomialNetwork(params.z_dim, params.z_dim * params.u_dim, params.g_degree, lim=params.lim)
        self.h = PolynomialNetwork(params.z_dim, params.y_red_dim, params.h_degree, lim=params.lim)
        self.dt = params.dt
        # self.f = FFNetwork(params_f.input, params_f.output, params_f.intermediate_layers, sigmoid=params_f.sigmoid,
        #                    constant_f=params_f.constant_f, constant_B=params_f.constant_B, activation=params_f.activation)
        # self.g = FFNetwork(params_g.input, params_g.output, params_g.intermediate_layers, sigmoid=params_g.sigmoid,
        #                    constant_f=params_g.constant_f, constant_B=params_g.constant_B, activation=params_g.activation)

    def encode(self, y):
        return self.encoder(y)

    def decode(self, y_red):
        return self.decoder(y_red)

    def forward_z(self, z, u):
        z_dot = self.f(z) + (self.g(z).view(z.shape[0], z.shape[1], u.shape[1]) @ u[:,:,None]).squeeze(-1)
        z_tp1 = z + self.dt * z_dot
        y_red_tp1 = self.h(z_tp1)
        return z_tp1, y_red_tp1

    def forward_z_horizon(self, z_init, u):
        """
        :param z_init: in shape (batch_size, z_dim)
        :param u: in shape (batch_size, horizon, u_dim)
        :return: z_propagated: in shape (batch_size, horizon, z_dim)
        """
        zs = [z_init]
        ys = [self.h(zs[-1])]
        for t in range(u.shape[1]-1):
            z_tp1, y_tp1 = self.forward_z(zs[-1], u[:, t, :])
            zs.append(z_tp1)
            ys.append(y_tp1)
        zs = torch.stack(zs, dim=1)
        ys = torch.stack(ys, dim=1)
        return zs, ys

    def forward(self, y, u):
        z = self.encoder(y)
        z_dot = self.f(z) + self.g(z) @ u
        z_tp1 = z + self.dt * z_dot
        y_red_tp1 = self.h(z_tp1)
        return z_tp1, y_red_tp1

    def save_network_parameters(self, filename):
        torch.save(self.state_dict(), filename)

    def load_network_parameters(self, filename):
        self.load_state_dict(torch.load(filename))

class SupervisedError(nn.Module):
    """
    Encoder, dynamics
    """
    def __init__(self, params):
        super(SupervisedError, self).__init__()
        x_channels = 1
        self.net = nn.Sequential(
            nn.Linear(params.z_dim, params.hidden_dim), nn.Tanh(), nn.Linear(params.hidden_dim, params.hidden_dim),
            nn.Tanh(), nn.Linear(params.hidden_dim, 1) , nn.Sigmoid()
        )
    def forward(self, y):
        return self.net(y)

    def save_network_parameters(self, filename):
        torch.save(self.state_dict(), filename)

    def load_network_parameters(self, filename):
        self.load_state_dict(torch.load(filename))

class SupervisedDinoError(nn.Module):
    """
    Encoder, dynamics
    """
    def __init__(self, params):
        super(SupervisedDinoError, self).__init__()
        self.net = head(params, params.x_dim_error, [512, 512, 512], 1)
    def forward(self, y):
        return self.net(y)

    def save_network_parameters(self, filename):
        torch.save(self.state_dict(), filename)

    def load_network_parameters(self, filename):
        self.load_state_dict(torch.load(filename))

class SupervisedDinoErrorObservability(nn.Module):
    """
    Encoder, dynamics
    """
    def __init__(self, params):
        super(SupervisedDinoErrorObservability, self).__init__()
        self.net = head(params, params.x_dim_error, [512, 512, 512], 1)
    def forward(self, y):
        return self.net(y)

    def save_network_parameters(self, filename):
        torch.save(self.state_dict(), filename)

    def load_network_parameters(self, filename):
        self.load_state_dict(torch.load(filename))

class SupervisedDino(nn.Module):
    """
    Encoder, dynamics
    """
    def __init__(self, params):
        super(SupervisedDino, self).__init__()
        self.net = head(params, params.z_dim, [512] * 3, params.y_red_dim)
    def forward(self, y):
        return self.net(y)

    def save_network_parameters(self, filename):
        torch.save(self.state_dict(), filename)

    def load_network_parameters(self, filename):
        self.load_state_dict(torch.load(filename))

class SupervisedDinoObservability(nn.Module):
    """
    Encoder, dynamics
    """
    def __init__(self, params):
        super(SupervisedDinoObservability, self).__init__()
        self.net = head(params, params.z_dim, [512] * 3, params.y_red_dim)
        self.C = nn.Parameter(torch.randn(params.y_red_dim, params.x_dim))
    def forward(self, y):
        return self.net(y)

    def save_network_parameters(self, filename):
        torch.save(self.state_dict(), filename)

    def load_network_parameters(self, filename):
        self.load_state_dict(torch.load(filename))

class SupervisedDinoObservabilityLarge(nn.Module):
    """
    Encoder, dynamics
    """
    def __init__(self, params):
        super(SupervisedDinoObservabilityLarge, self).__init__()
        self.net = head(params, params.z_dim, [1024] * 8, params.y_red_dim)
        self.C = nn.Parameter(torch.randn(params.y_red_dim, params.x_dim))
    def forward(self, y):
        return self.net(y)

    def save_network_parameters(self, filename):
        torch.save(self.state_dict(), filename)

    def load_network_parameters(self, filename):
        self.load_state_dict(torch.load(filename))

class SupervisedDinoObservabilityLargeUnicycle(nn.Module):
    """
    Encoder, dynamics
    """
    def __init__(self, params):
        super(SupervisedDinoObservabilityLargeUnicycle, self).__init__()
        self.net = head(params, params.z_dim, [512] * 2, params.y_red_dim)
        self.C = nn.Parameter(torch.randn(params.y_red_dim, params.x_dim))
    def forward(self, y):
        return self.net(y)

    def save_network_parameters(self, filename):
        torch.save(self.state_dict(), filename)

    def load_network_parameters(self, filename):
        self.load_state_dict(torch.load(filename))

class SupervisedDinoObservabilityBoundQuadrotor(nn.Module):
    """
    Encoder, dynamics
    """
    def __init__(self, params=None, multi=False, hidden=(512, 512, 512), activation="Mish"):
        super(SupervisedDinoObservabilityBoundQuadrotor, self).__init__()
        if params is None:
            self.net = mlp([5, *hidden, 5 if multi else 1], activation)
        else:
            self.net = mlp([params.y_red_dim, 1024, 1024, 1024, 1024, 1], first="Tanh")
    def forward(self, y):
        return self.net(y)

    def save_network_parameters(self, filename):
        torch.save(self.state_dict(), filename)

    def load_network_parameters(self, filename):
        self.load_state_dict(torch.load(filename))

class SupervisedDinoObservabilityBoundRope(nn.Module):
    """
    Encoder, dynamics
    """
    def __init__(self, params=None, multi=False, hidden=(1024, 1024, 1024, 1024), activation="Mish"):
        super(SupervisedDinoObservabilityBoundRope, self).__init__()
        if params is None:
            self.net = mlp([21, *hidden, 21 if multi else 1], activation)
        else:
            self.net = mlp([params.y_red_dim, 1024, 1024, 1024, 1024, 1], first="Tanh")
    def forward(self, y):
        return self.net(y)

    def save_network_parameters(self, filename):
        torch.save(self.state_dict(), filename)

    def load_network_parameters(self, filename):
        self.load_state_dict(torch.load(filename))

class SupervisedDinoObservabilityLargeQuadrotor(nn.Module):
    """
    Encoder, dynamics
    """
    def __init__(self, params):
        super(SupervisedDinoObservabilityLargeQuadrotor, self).__init__()
        self.net = head(params, params.z_dim, [512] * 4, params.y_red_dim)
        self.C = nn.Parameter(torch.randn(params.y_red_dim, params.x_dim))
    def forward(self, y):
        return self.net(y)

    def save_network_parameters(self, filename):
        torch.save(self.state_dict(), filename)

    def load_network_parameters(self, filename):
        self.load_state_dict(torch.load(filename))
class SupervisedDinoLinear(nn.Module):
    """
    Encoder, dynamics
    """
    def __init__(self, params):
        super(SupervisedDinoLinear, self).__init__()
        x_channels = 1
        self.net = nn.Sequential(
            nn.Linear(params.z_dim, params.y_red_dim)#, nn.Tanh()
        )
    def forward(self, y):
        return self.net(y)

    def save_network_parameters(self, filename):
        torch.save(self.state_dict(), filename)

    def load_network_parameters(self, filename):
        self.load_state_dict(torch.load(filename))
class ContrastiveModelKnown(nn.Module):
    """
    Encoder, dynamics
    """
    def __init__(self, params):
        super(ContrastiveModelKnown, self).__init__()
        x_channels = 1
        # 24x24 architecture
        self.encoder = nn.Sequential(
            Flatten(),
            nn.Linear(576, 1024), nn.ELU(), nn.Linear(1024, 512), nn.ELU(),
            nn.Linear(512, params.y_red_dim)  # , nn.Tanh()
        )
        self.decoder = nn.Sequential(nn.Linear(params.y_red_dim, 512),
             nn.Linear(512, 1024), nn.ELU(),
             nn.ELU(), nn.Linear(1024, 576),
             nn.Sigmoid()
        )

        if params.get("image_size"):  # the same for images of another size
            self.encoder, self.decoder = image_mlp(params.image_size, 1, params.y_red_dim, params.y_red_dim, [512, 512], [512, 512],
                                                   "LeakyReLU")

        self.f = PolynomialNetwork(params.z_dim, params.z_dim, params.f_degree, lim=params.lim)
        self.g = PolynomialNetwork(params.z_dim, params.z_dim * params.u_dim, params.g_degree, lim=params.lim)
        self.h = PolynomialNetwork(params.z_dim, params.y_red_dim, params.h_degree, lim=params.lim)
        self.dt = params.dt

    def encode(self, y):
        return self.encoder(y)

    def decode(self, y_red):
        return self.decoder(y_red)

    def forward_z(self, z, u):
        z_dot = self.f(z) + (self.g(z).view(z.shape[0], z.shape[1], u.shape[1]) @ u[:,:,None]).squeeze(-1)
        z_tp1 = z + self.dt * z_dot
        y_red_tp1 = self.h(z_tp1)/self.h.coeffs.norm()
        return z_tp1, y_red_tp1

    def forward_z_horizon(self, z_init, u):
        """
        :param z_init: in shape (batch_size, z_dim)
        :param u: in shape (batch_size, horizon, u_dim)
        :return: z_propagated: in shape (batch_size, horizon, z_dim)
        """
        zs = [z_init]
        ys = [self.h(zs[-1])/self.h.coeffs.norm()]
        for t in range(u.shape[1]-1):
            z_tp1, y_tp1 = self.forward_z(zs[-1], u[:, t, :])
            zs.append(z_tp1)
            ys.append(y_tp1)
        zs = torch.stack(zs, dim=1)
        ys = torch.stack(ys, dim=1)
        return zs, ys

    def forward(self, y, u):
        z = self.encoder(y)
        z_dot = self.f(z) + self.g(z) @ u
        z_tp1 = z + self.dt * z_dot
        y_red_tp1 = self.h(z_tp1)
        return z_tp1, y_red_tp1

    def save_network_parameters(self, filename):
        torch.save(self.state_dict(), filename)

    def load_network_parameters(self, filename):
        self.load_state_dict(torch.load(filename))

class ContrastiveModelKnownCT(nn.Module):
    """
    Encoder, dynamics
    """
    def __init__(self, params):
        super(ContrastiveModelKnownCT, self).__init__()
        self.encoder, self.decoder = two_image_networks(params, params.enc_dim)

        self.f = PolynomialNetwork_t(params.z_dim, params.z_dim, params.f_degree, lim=params.lim, sc=params.sc)
        self.g = PolynomialNetwork(params.z_dim, params.z_dim * params.u_dim, params.g_degree, lim=params.lim, sc=params.sc)
        self.h = PolynomialNetwork(params.z_dim, params.y_red_dim, params.h_degree, lim=params.lim)
        self.dt = params.dt

    def encode(self, y):
        return self.encoder(y)

    def decode(self, y_red):
        return self.decoder(y_red)

    def dynamics_deriv_eval(self, t, z):
        u = torch.sin(2*np.pi*t)[:,None]
        z_dot = self.f(t, z) + (self.g(z).view(z.shape[0], z.shape[1], u.shape[1]) @ u[:,:,None]).squeeze(-1)
        return z_dot

    def forward_z(self, z, u):
        z_dot = self.f(z) + (self.g(z).view(z.shape[0], z.shape[1], u.shape[1]) @ u[:,:,None]).squeeze(-1)
        z_tp1 = z + self.dt * z_dot
        y_red_tp1 = self.h(z_tp1)/self.h.coeffs.norm()
        return z_tp1, y_red_tp1

    def forward_z_horizon(self, z_init, u):
        """
        :param z_init: in shape (batch_size, z_dim)
        :param u: in shape (batch_size, horizon, u_dim)
        :return: z_propagated: in shape (batch_size, horizon, z_dim)
        """
        zs = [z_init]
        ys = [self.h(zs[-1])/self.h.coeffs.norm()]
        for t in range(u.shape[1]-1):
            z_tp1, y_tp1 = self.forward_z(zs[-1], u[:, t, :])
            zs.append(z_tp1)
            ys.append(y_tp1)
        zs = torch.stack(zs, dim=1)
        ys = torch.stack(ys, dim=1)
        return zs, ys

    def forward(self, y, u):
        z = self.encoder(y)
        z_dot = self.f(z) + self.g(z) @ u
        z_tp1 = z + self.dt * z_dot
        y_red_tp1 = self.h(z_tp1)
        return z_tp1, y_red_tp1

    def save_network_parameters(self, filename):
        torch.save(self.state_dict(), filename)

    def load_network_parameters(self, filename):
        self.load_state_dict(torch.load(filename))

class ContrastiveModelNN(nn.Module):
    """
    Encoder, dynamics
    """
    def __init__(self, params):
        super(ContrastiveModelNN, self).__init__()
        self.encoder, self.decoder = two_image_networks(params, params.z_dim)

        self.f = nn.Sequential(nn.Linear(params.z_dim, 128),
                                     nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
                                     nn.Linear(128, params.z_dim)
                                     )
        self.g = nn.Sequential(nn.Linear(params.z_dim, 128),
                                     nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
                                     nn.Linear(128, params.z_dim)
                                     )
        self.h = nn.Sequential(nn.Linear(params.z_dim, 128),
                                     nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
                                     nn.Linear(128, params.y_red_dim)
                                     )
        self.dt = params.dt

    def encode(self, y):
        return self.encoder(y)

    def decode(self, y_red):
        return self.decoder(y_red)

    def dynamics_deriv_eval(self, t, z):
        u = torch.sin(2*np.pi*t)[:,None]
        z_dot = self.f(z) + (self.g(z).view(z.shape[0], z.shape[1], u.shape[1]) @ u[:,:,None]).squeeze(-1)
        return z_dot

    def forward_z(self, z, u):
        z_dot = self.f(z) + (self.g(z).view(z.shape[0], z.shape[1], u.shape[1]) @ u[:,:,None]).squeeze(-1)
        z_tp1 = z + self.dt * z_dot
        y_red_tp1 = self.h(z_tp1)/self.h.coeffs.norm()
        return z_tp1, y_red_tp1

    def forward_z_horizon(self, z_init, u):
        """
        :param z_init: in shape (batch_size, z_dim)
        :param u: in shape (batch_size, horizon, u_dim)
        :return: z_propagated: in shape (batch_size, horizon, z_dim)
        """
        zs = [z_init]
        ys = [self.h(zs[-1])/self.h.coeffs.norm()]
        for t in range(u.shape[1]-1):
            z_tp1, y_tp1 = self.forward_z(zs[-1], u[:, t, :])
            zs.append(z_tp1)
            ys.append(y_tp1)
        zs = torch.stack(zs, dim=1)
        ys = torch.stack(ys, dim=1)
        return zs, ys

    def forward(self, y, u):
        z = self.encoder(y)
        z_dot = self.f(z) + self.g(z) @ u
        z_tp1 = z + self.dt * z_dot
        y_red_tp1 = self.h(z_tp1)
        return z_tp1, y_red_tp1

    def save_network_parameters(self, filename):
        torch.save(self.state_dict(), filename)

    def load_network_parameters(self, filename):
        self.load_state_dict(torch.load(filename))