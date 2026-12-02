# Training subset of Mol-CADiff / SACS; source and licensing are identified in README.md.
import os
import random
from pathlib import Path

import torch
from accelerate import Accelerator
from ema_pytorch import EMA
from tqdm.auto import tqdm
from transformers import get_scheduler
from . import optimizer
from .diffusion import exists
from .torch_utils import compute_grad_norm


def cycle(dl):
    while True:
        for data in dl:
            yield data


def set_seeds(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


class Trainer(object):
    def __init__(
        self,
        args,
        diffusion,
        dataloader,
        val_dataloader,
        val_full_dataloader,
        bart_model,
        *,
        train_batch_size = 16,
        eval_batch_size = 64,
        gradient_accumulate_every = 1,
        train_lr = 1e-4,
        train_num_steps = 100000,
        lr_schedule = 'cosine',
        num_warmup_steps = 500,
        ema_update_every = 10,
        ema_decay = 0.995,
        adam_betas = (0.9, 0.99),
        adam_weight_decay = 0.01,
        save_and_sample_every = 100,
        num_samples = 25,
        results_folder = './results',
        amp = False,
        mixed_precision = 'no',
        split_batches = True,
        experiment_name=None,
        dif_model_name=None
    ):
        super().__init__()


        set_seeds(42)

        self.args = args
        self.experiment_name=experiment_name
        self.accelerator = Accelerator(
            split_batches = split_batches,
            mixed_precision = mixed_precision,
            log_with="tensorboard",
            project_dir=results_folder
        )

        if self.accelerator.is_main_process:
            run = os.path.split(__file__)[-1].split(".")[0]           
            sanitized_config = {
                k: v if isinstance(v, (int, float, str, bool)) else str(v)
                for k, v in args.__dict__.items()
                if k != 'train'  
            }
            self.accelerator.init_trackers(
                project_name=experiment_name,
                config=sanitized_config
            )

        self.accelerator.native_amp = amp
        self.num_timesteps = diffusion.num_timesteps
        self.diffusion = diffusion
        self.mask = None

        self.num_samples = num_samples
        self.save_and_sample_every = save_and_sample_every

        self.train_batch_size = train_batch_size
        self.eval_batch_size = eval_batch_size
        self.gradient_accumulate_every = gradient_accumulate_every

        self.train_num_steps = train_num_steps

        self.bart_model = bart_model.to("cuda")



        self.dataloader = dataloader
        self.val_dataloader = val_dataloader
        self.val_full_dataloader = val_full_dataloader

        self.opt = optimizer.get_adamw_optimizer(diffusion.parameters(), lr = train_lr, betas = adam_betas, weight_decay=adam_weight_decay)

        self.opt_decoder = optimizer.get_adamw_optimizer(list(self.bart_model.parameters()), lr = 0.001, betas = adam_betas, weight_decay=adam_weight_decay)

        lr_scheduler = get_scheduler(
            lr_schedule,
            optimizer=self.opt,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=train_num_steps,
        )


        if self.accelerator.is_main_process:
            self.ema = EMA(diffusion, beta = ema_decay, update_every = ema_update_every, power=3/4)

            self.results_folder = Path(results_folder)
            self.results_folder.mkdir(exist_ok = True)


        self.step = 0


        self.diffusion, self.bart_model, self.opt, self.dataloader, self.lr_scheduler, self.val_dataloader = self.accelerator.prepare(self.diffusion, self.bart_model, self.opt, self.dataloader, lr_scheduler, self.val_dataloader)
        self.data_iter = cycle(self.dataloader)
        self.val_iter = cycle(self.val_dataloader)
        self.reference_dict = {}
        self.dif_model_name=dif_model_name

    def save(self):

        data = {
            'step': self.step,
            'model': self.accelerator.get_state_dict(self.diffusion),
            'decoder': self.bart_model.decoder.state_dict(),
            'opt': self.opt.state_dict(),
            'ema': self.ema.state_dict(),
            'scaler': self.accelerator.scaler.state_dict() if exists(self.accelerator.scaler) else None
        }

        torch.save(data, str(self.results_folder / self.dif_model_name)   + f'.pt')

    def train(self):
        accelerator = self.accelerator
        device = accelerator.device
        epoch_loss=0.0
        cur_epoch=0

        with tqdm(initial = self.step, total = self.train_num_steps, disable = not accelerator.is_main_process) as pbar:

            while self.step < self.train_num_steps:
                
                total_loss = 0.


                for grad_accum_step in range(self.gradient_accumulate_every):
                    data = next(self.data_iter)
                    
                    with torch.no_grad():
                        latent, context = self.bart_model.forward_encoder(*data)
                           

                        mask = torch.ones((latent.shape[0], latent.shape[1]), dtype=bool, device=latent.device)
                        if self.args.normalize_latent:
                            if self.step==0 and grad_accum_step==0:
                                latent_vecs = latent[mask]
                                
                                
                                self.diffusion.latent_mean = torch.mean(latent_vecs, dim=0)
                                self.ema.ema_model.latent_mean = self.diffusion.latent_mean

                                
                                self.diffusion.latent_scale = torch.std(latent_vecs-self.diffusion.latent_mean, unbiased=False)

                                self.ema.ema_model.latent_scale = self.diffusion.latent_scale
                            latent = self.diffusion.normalize_latent(latent)
                            

                        

                    with self.accelerator.autocast():
                        loss = self.diffusion(latent, context, mask)
                        loss = loss / self.gradient_accumulate_every
                        total_loss += loss.item()
                        epoch_loss+=loss.item()
                    self.accelerator.backward(loss)

                    


                accelerator.wait_for_everyone()

                grad_norm = compute_grad_norm(self.diffusion.parameters())

                accelerator.clip_grad_norm_(self.diffusion.parameters(), 1.0)
                if not self.args.resume_training:
                    self.opt.step()
                    self.lr_scheduler.step()
                    self.opt.zero_grad()

                accelerator.wait_for_everyone()

           
                

                self.step += 1
                if accelerator.is_main_process:
                    self.ema.to(device)
                    self.ema.update()

                           
                    if self.step %len(self.dataloader)==0:
                        avg_epoch_loss = epoch_loss / len(self.dataloader)
                        logs = {"epoch_loss": avg_epoch_loss}
                        epoch_loss = 0.0  # Reset epoch loss
                        pbar.set_postfix(**logs)
                        accelerator.log(logs, step=cur_epoch)
                        cur_epoch+=1
                    if self.step % self.save_and_sample_every == 0:
                        self.save()
                        self.diffusion.train() 

                pbar.update(1)

        accelerator.print('training complete')
