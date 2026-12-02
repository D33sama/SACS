# Training subset of Mol-CADiff / SACS; source and licensing are identified in README.md.
import torch
import torch.nn as nn
import rdkit.Chem as Chem
import torch.nn.functional as F
from poly_hgraph.mol_graph import MolGraph
from poly_hgraph.encoder import HierMPNEncoder
from poly_hgraph.decoder import HierMPNDecoder
from poly_hgraph.nnutils import *
from torch_geometric.data import Dataset, Data
import numpy as np
class HierVAE(nn.Module):
    def __init__(self, args):
        super(HierVAE, self).__init__()
        self.encoder = HierMPNEncoder(args.vocab, args.atom_vocab, args.rnn_type, args.embed_size, args.hidden_size, args.depthT, args.depthG, args.dropout)
        self.decoder = HierMPNDecoder(args.vocab, args.atom_vocab, args.rnn_type, args.embed_size, args.hidden_size, args.latent_size, args.diterT, args.diterG, args.dropout)
        self.latent_size = args.latent_size

        self.R_mean = nn.Linear(args.hidden_size, args.latent_size)
        self.R_var = nn.Linear(args.hidden_size, args.latent_size)


        self.ln_graph = None
        self.graph_proj = None
        self.query_tokens = None

        self.new_graph_proj = nn.Linear(args.graph_hidden, args.hidden_size)
        self.new_text_proj = nn.Linear(args.text_hidden, args.latent_size)
        self.temperature = 0.1

    def rsample(self, z_vecs, W_mean, W_var, perturb=True):
        batch_size = z_vecs.size(0)
        z_mean = W_mean(z_vecs)
        z_log_var = -torch.abs( W_var(z_vecs) )
        kl_loss = -0.5 * torch.sum(1.0 + z_log_var - z_mean * z_mean - torch.exp(z_log_var)) / batch_size
        epsilon = torch.randn_like(z_mean).cuda()
        z_vecs = z_mean + torch.exp(z_log_var / 2) * epsilon if perturb else z_mean
        return z_vecs, kl_loss

    def forward_encoder(self, graphs, tensors, graph_blip, orders, text_input):
        graph = Data(x=torch.from_numpy(np.stack(graph_blip[0])).cuda(), edge_index=torch.from_numpy(np.stack(graph_blip[1])).cuda(), edge_attr=torch.from_numpy(np.stack(graph_blip[2])).cuda())
        graph.batch = torch.from_numpy(np.stack(graph_blip[3])).cuda()
        text_input = torch.from_numpy(np.stack(text_input)).cuda()
        
        batch_node, batch_mask = self.encoder(graph)

        # --------------------------------------------------
        # Select latent extraction path.
        #
        # original:
        #   Exact Mol-CADiff behavior used by the published
        #   diffusion pipeline.
        #
        # consistent_ln:
        #   Match the VAE-training representation path by
        #   applying the already-loaded ln_graph module before
        #   graph projection and molecular pooling.
        # --------------------------------------------------
        latent_path = getattr(self, "latent_path", "original")

        if latent_path == "partial_ln":
            alpha = float(getattr(self, "latent_alpha", 0.75))
            if not (0.0 <= alpha <= 1.0):
                raise ValueError("latent_alpha must be finite and in [0, 1]")
            # Endpoints use the unchanged original / consistent-LN branches.
            if alpha == 0.0:
                latent_path = "original"
            elif alpha == 1.0:
                latent_path = "consistent_ln"

        if latent_path == "partial_ln":
            raw_feat = self.graph_proj(batch_node)
            raw_feat = self.encoder.pool(raw_feat[batch_mask], graph.batch)
            h_raw = self.new_graph_proj(raw_feat)

            ln_node = self.ln_graph(batch_node, batch_mask)
            ln_feat = self.graph_proj(ln_node)
            ln_feat = self.encoder.pool(ln_feat[batch_mask], graph.batch)
            h_ln = self.new_graph_proj(ln_feat)

            root_vecs = (1.0 - alpha) * h_raw + alpha * h_ln
        else:
            if latent_path == "consistent_ln":
                batch_node = self.ln_graph(batch_node, batch_mask)
            elif latent_path != "original":
                raise ValueError(
                    "Unknown latent_path: %s" % latent_path
                )

            graph_feats_all = self.graph_proj(batch_node)
            graph_feats_all = self.encoder.pool(
                graph_feats_all[batch_mask],
                graph.batch
            )
            root_vecs = self.new_graph_proj(graph_feats_all)
        text_rep = text_input
        
        root_vecs, kl_div = self.rsample(root_vecs, self.R_mean, self.R_var)
        return root_vecs, text_rep
