# Training subset of Mol-CADiff / SACS; source and licensing are identified in README.md.
import math
import random
from collections import namedtuple

import torch
from torch import nn
import torch.nn.functional as F

ModelPrediction = namedtuple('ModelPrediction', ['pred_noise', 'pred_x_start'])


def exists(x):
    return x is not None


def default(val, d):
    if exists(val):
        return val
    return d() if callable(d) else d


def extract(a, t, x_shape):
    b, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))


def linear_beta_schedule(timesteps):
    scale = 1000 / timesteps
    beta_start = scale * 0.0001
    beta_end = scale * 0.02
    return torch.linspace(beta_start, beta_end, timesteps, dtype = torch.float64)


def cosine_beta_schedule(timesteps, s = 0.008):
    """
    cosine schedule
    as proposed in https://openreview.net/forum?id=-NEXDKk8gZ
    """
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype = torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0, 0.999)


def split_integer_exp_decay(S, ar_step_decay=1.0):
    if ar_step_decay == 1.0:
        N = random.randint(1, S)
    else:
        base = (1 - ar_step_decay) / (1 - math.pow(ar_step_decay, S))
        p = [base * math.pow(ar_step_decay, i) for i in range(S)]
        N = random.choices(list(range(1, S + 1)), p, k=1)[0]

    cumsum = [0] + sorted(random.sample(range(1, S), N - 1)) + [S]
    result = [cumsum[i+1] - cumsum[i] for i in range(len(cumsum) - 1)]
    return result, cumsum


def get_ar_weights(split_sizes, cumsum, max_weight, min_weight, schedule="linear"):
    assert max_weight >= min_weight
    if max_weight == min_weight:
        return torch.tensor(min_weight)

    weights = []
    full_len = cumsum[-1]
    if schedule == "cosine":
        for size, x in zip(split_sizes, cumsum[:-1]):
            weights.extend(
                size * [
                    math.cos(math.pi / full_len * x) * (max_weight - min_weight) / 2 + 
                    (max_weight + min_weight) / 2
                ]
            )
    elif schedule == "linear":
        for size, x in zip(split_sizes, cumsum[:-1]):
            weights.extend(size * [max_weight - (max_weight - min_weight) / full_len * x])
    else:
        raise NotImplementedError

    return torch.tensor(weights)


def get_attn_mask(sample_len, cond_len, split_sizes=None, cumsum=None):
    visiable_len = sample_len - split_sizes[-1]
    ctx_len = cond_len + visiable_len
    seq_len = ctx_len + sample_len

    attn_mask = torch.ones(size=(seq_len, seq_len))
    attn_mask[:, :cond_len] = 0

    # build `triangle` masks
    triangle1 = torch.ones(size=(visiable_len, visiable_len))
    triangle2 = torch.ones(size=(sample_len, visiable_len))
    triangle3 = torch.ones(size=(sample_len, sample_len))
    for i in range(len(split_sizes) - 1):
        triangle1[cumsum[i]:cumsum[i+1], 0:cumsum[i+1]] = 0
        triangle2[cumsum[i+1]:cumsum[i+2], 0:cumsum[i+1]] = 0
    for i in range(len(split_sizes)):
        triangle3[cumsum[i]:cumsum[i+1], cumsum[i]:cumsum[i+1]] = 0

    # copy mask to attention mask
    attn_mask[cond_len:ctx_len, cond_len:ctx_len] = triangle1
    attn_mask[ctx_len:, cond_len:ctx_len] = triangle2
    attn_mask[ctx_len:, ctx_len:] = triangle3

    return attn_mask[None, None, :, :]


class GaussianDiffusion(nn.Module):
    def __init__(
        self,
        model,
        *,
        timesteps = 1000,
        sampling_timesteps = None,
        loss_type = 'l1',
        objective = 'pred_noise',
        beta_schedule = 'cosine',
        p2_loss_weight_gamma = 0., # p2 loss weight, from https://arxiv.org/abs/2204.00227 - 0 is equivalent to weight of 1 across time - 1. is recommended
        p2_loss_weight_k = 1,
        ddim_sampling_eta = 1.,
        class_unconditional_prob = 0.1, 
        ar_step_decay=0.9
    ):
        super().__init__()

        self.diffusion_model = model
        self.class_unconditional_prob = class_unconditional_prob

        self.latent_dim = self.diffusion_model.hidden_size
        self.self_condition = True
        if class_unconditional_prob > 0:
            self.class_unconditional_bernoulli = torch.distributions.Bernoulli(probs=class_unconditional_prob)

        self.objective = objective

        assert objective in {'pred_noise', 'pred_x0'}, 'objective must be either pred_noise (predict noise) or pred_x0 (predict image start)'

        if beta_schedule == 'linear':
            betas = linear_beta_schedule(timesteps)
        elif beta_schedule == 'cosine':
            betas = cosine_beta_schedule(timesteps)
        else:
            raise ValueError(f'unknown beta schedule {beta_schedule}')

        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value = 1.)

        timesteps, = betas.shape
        self.num_timesteps = int(timesteps)
        self.loss_type = loss_type

        # sampling related parameters

        self.sampling_timesteps = default(sampling_timesteps, timesteps) # default num sampling timesteps to number of timesteps at training

        assert self.sampling_timesteps <= timesteps
        self.ddim_sampling_eta = ddim_sampling_eta

        # helper function to register buffer from float64 to float32

        register_buffer = lambda name, val: self.register_buffer(name, val.to(torch.float32))

        register_buffer('betas', betas)
        register_buffer('alphas_cumprod', alphas_cumprod)
        register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)


        register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1. - alphas_cumprod))
        register_buffer('log_one_minus_alphas_cumprod', torch.log(1. - alphas_cumprod))
        register_buffer('sqrt_recip_alphas_cumprod', torch.sqrt(1. / alphas_cumprod))
        register_buffer('sqrt_recipm1_alphas_cumprod', torch.sqrt(1. / alphas_cumprod - 1))


        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)


        register_buffer('posterior_variance', posterior_variance)


        register_buffer('posterior_log_variance_clipped', torch.log(posterior_variance.clamp(min =1e-20)))
        register_buffer('posterior_mean_coef1', betas * torch.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod))
        register_buffer('posterior_mean_coef2', (1. - alphas_cumprod_prev) * torch.sqrt(alphas) / (1. - alphas_cumprod))


        register_buffer('p2_loss_weight', (p2_loss_weight_k + alphas_cumprod / (1 - alphas_cumprod)) ** -p2_loss_weight_gamma)

        register_buffer('latent_mean', torch.tensor([0]*self.latent_dim))
        register_buffer('latent_scale', torch.tensor(1))
        self.ar_step_decay=ar_step_decay

    def predict_start_from_noise(self, x_t, t, noise):
        return (
            extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t -
            extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise
        )

    def predict_noise_from_start(self, x_t, t, x0):
        return (
            (extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t - x0) / \
            extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape)
        )

    def normalize_latent(self, x_start):
        eps = 1e-5 
                
        return (x_start-self.latent_mean)/(self.latent_scale+eps)

    def diffusion_model_predictions(self, x, mask, t, noise=None,x_self_cond = None,x_start=None, w = 1):
        
        if x_self_cond is None:
            x_self_cond = self.diffusion_model.null_embedding(torch.zeros(1, dtype=torch.long, device=x.device)).repeat(x.shape[0], 1)
        if x_start!=None:
            training_phase=True
            L = x.shape[1]
            split_sizes, cumsum = split_integer_exp_decay(L, self.ar_step_decay)
            cond_len = self.diffusion_model.num_cond_tokens
            attn_mask = get_attn_mask(L, cond_len, split_sizes, cumsum) 
            attn_mask = attn_mask.bool().to(x.device)
            ar_weights = get_ar_weights(
                split_sizes, 
                cumsum, 
                max_weight=2.0, 
                min_weight=1.0, 
                schedule="linear"
            )
            ar_weights = ar_weights.to(x.device).reshape(1, -1, 1)
            model_output = self.diffusion_model(xn=x, 
                                                t=t,
                                                x=x_start,
                                                y=x_self_cond,
                                                attn_mask=attn_mask,
                                                last_split_size=split_sizes[-1],
                                                noise=noise)
        else:
            training_phase=False
            kv_cache = {i:{"k": None, "v": None} for i in range(len(self.diffusion_model.blocks))}

            y_embed = self.diffusion_model.y_embedder(x_self_cond)
            D = self.diffusion_model.hidden_size
            L = self.diffusion_model.num_patches
            c = self.diffusion_model.latent_channels
            p = self.diffusion_model.patch_size
            cond_len = self.diffusion_model.num_cond_tokens
            patch_dim = c * p ** 2
            y_embed = y_embed.reshape(-1, cond_len, D)
            cond = y_embed + self.diffusion_model.cond_pos_embed
            self.diffusion_model.forward_cache_update(cond, kv_cache=kv_cache)
            x = x.reshape(x.shape[0], -1, patch_dim)
            model_output=self.diffusion_model.forward_inference(xn=x,
                                                                t=t,
                                                                kv_cache=kv_cache,
                                                                pos_embed=self.diffusion_model.pos_embed.repeat(x_self_cond.shape[0], 1, 1))
            model_output=model_output.squeeze()
            x=x.squeeze()
        if w!=1:
            uncond = self.diffusion_model.null_embedding(torch.zeros(1, dtype=torch.long, device=x.device)).repeat(model_output.shape[0], 1)
            y_embed = self.diffusion_model.y_embedder(uncond)
            D = self.diffusion_model.hidden_size
            L = self.diffusion_model.num_patches
            c = self.diffusion_model.latent_channels
            p = self.diffusion_model.patch_size
            cond_len = self.diffusion_model.num_cond_tokens
            patch_dim = c * p ** 2
            y_embed = y_embed.reshape(-1, cond_len, D)
            cond = y_embed + self.diffusion_model.cond_pos_embed
            self.diffusion_model.forward_cache_update(cond, kv_cache=kv_cache)
            x = x.reshape(x.shape[0], -1, patch_dim)
            model_output_un = self.diffusion_model.forward_inference(xn=x, 
                                                                     t=t,
                                                                     kv_cache=kv_cache,
                                                                     pos_embed=self.diffusion_model.pos_embed.repeat(x_self_cond.shape[0], 1, 1)
                                                                     )
            model_output_un=model_output_un.squeeze()
            model_output = w * model_output + (1 - w) * model_output_un
            x=x.squeeze()

        if self.objective == 'pred_noise':
            pred_noise = model_output
            x_start = self.predict_start_from_noise(x, t, pred_noise)

        elif self.objective == 'pred_x0':
            x_start = model_output
            pred_noise = self.predict_noise_from_start(x, t, x_start)
        
        if training_phase:
            return ModelPrediction(pred_noise, x_start),ar_weights
        else:
            return ModelPrediction(pred_noise, x_start)

    def q_sample(self, x_start, t, noise=None):
        noise = default(noise, lambda: torch.randn_like(x_start))

        return (
            extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start +
            extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

    @property
    def loss_fn(self):
        if self.loss_type == 'l1':
            return F.l1_loss
        elif self.loss_type == 'l2':
            return F.mse_loss
        elif self.loss_type == 'smooth_l1':
            return F.smooth_l1_loss
        else:
            raise ValueError(f'invalid loss type {self.loss_type}')

    def p_losses(self, x_start, context, mask, t, noise = None):
        noise = default(noise, lambda: torch.randn_like(x_start))
        x = self.q_sample(x_start = x_start, t = t, noise = noise)
        if self.class_unconditional_prob > 0:
            class_unconditional_mask = self.class_unconditional_bernoulli.sample((x_start.shape[0],1)).bool().squeeze()
            context[class_unconditional_mask, :] = self.diffusion_model.null_embedding(torch.zeros(1, dtype=torch.long, device=x.device))
        x_self_cond = context
        predictions,ar_weights = self.diffusion_model_predictions(x=x, mask=mask, t=t, noise=noise,x_self_cond=x_self_cond,x_start=x_start)        
        loss = self.loss_fn(predictions.pred_x_start, x_start, reduction='none')  
        ar_weights = ar_weights.squeeze(-1)  
        ar_weights = ar_weights.expand_as(loss)  
        loss = loss * ar_weights
        return loss.mean()

    def forward(self, txt_latent, context, mask, *args, **kwargs):
        b, d, device = *txt_latent.shape, txt_latent.device
        t = torch.randint(0, self.num_timesteps, (b,), device=device).long()
        return self.p_losses(txt_latent, context, mask, t, *args, **kwargs)
