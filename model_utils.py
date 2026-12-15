from abc import abstractmethod
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class BaseModel(nn.Module):
    """
    Base class for all models
    """

    @abstractmethod
    def forward(self, *inputs):
        """
        Forward pass logic

        :return: Model output
        """
        raise NotImplementedError

    def __str__(self):
        """
        Model prints with number of trainable parameters
        """
        model_parameters = filter(lambda p: p.requires_grad, self.parameters())
        params = sum([np.prod(p.size()) for p in model_parameters])
        return super().__str__() + "\nTrainable parameters: {}".format(params)


class ScaledDotProductAttention(nn.Module):
    def __init__(self, scale, dropout):
        super(ScaledDotProductAttention, self).__init__()
        self.scale = scale
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, bias=None, mask_attn=None):
        attn = torch.matmul(q / self.scale, k.transpose(-1, -2))
        
        if bias is not None:
            attn += bias

        if mask_attn is not None:
            attn += mask_attn
        
        attn = self.dropout(F.softmax(attn, dim=-1))
        output = torch.matmul(attn, v)
        
        return output, attn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, d_key, n_head, dropout):
        super(MultiHeadAttention, self).__init__()
        if d_model % n_head != 0:
            raise ValueError(
                "The hidden size is not a multiple of the number of attention heads"
            )
        self.n_head = n_head
        self.d_k = d_key // n_head
        self.fc_query = nn.Linear(d_model, d_key, bias=False)
        self.fc_key = nn.Linear(d_model, d_key, bias=False)
        self.fc_value = nn.Linear(d_model, d_key, bias=False)

        self.attention = ScaledDotProductAttention(
            scale=self.d_k**0.5, dropout=dropout
        )
        self.fc_out = nn.Linear(d_key, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def transpose_for_scores(self, x):
        """
        x has shape (*, L, C)
        return shape (*, nhead, L, C/nhead)
        """
        new_shape = x.shape[:-1] + (self.n_head, -1)
        x = x.view(*new_shape)
        return x.transpose(-3, -2)

    def forward(self, x, bias=None, mask_attn=None):
        q = self.transpose_for_scores(self.fc_query(x))
        k = self.transpose_for_scores(self.fc_key(x))
        v = self.transpose_for_scores(self.fc_value(x))

        x, attn_weight = self.attention(q, k, v, bias=bias, mask_attn=mask_attn)
        x = x.transpose(-3, -2)
        x = x.reshape(*x.shape[:-2], -1)
        x = self.dropout(self.fc_out(x))
        return x


class FeedForward(nn.Module):
    def __init__(self, d_model, dim_feedforward, dropout):
        super(FeedForward, self).__init__()
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.ff(x)


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, d_key, n_head, dim_feedforward, dropout):
        super(TransformerEncoderLayer, self).__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(
            d_model=d_model, d_key=d_key, n_head=n_head, dropout=dropout
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(
            d_model=d_model, dim_feedforward=dim_feedforward, dropout=dropout
        )

    def forward(self, x, bias, mask_attn):
        x = x + self.attn(self.norm1(x), bias, mask_attn = mask_attn)
        x = x + self.ffn(self.norm2(x))
        return x


class TransformerEncoder(nn.Module):
    def __init__(self, n_layer, **kwargs):
        super(TransformerEncoder, self).__init__()
        self.layers = nn.ModuleList(
            [TransformerEncoderLayer(**kwargs) for _ in range(n_layer)]
        )

    def forward(self, x, mask, mask_attn_embed):
        bias = torch.zeros((x.shape[0], x.shape[1], x.shape[1]), device=x.device)
        bias[mask.unsqueeze(1).expand_as(bias)] = -10000
        bias = bias.unsqueeze(1)
        mask_attn_embed = mask_attn_embed.to(dtype=x.dtype)

        embs = []
        
        for module in self.layers:
            x = module(x, bias, mask_attn_embed)
            embs.append(x[:, 0])
        return x, embs


class RawCountEncoding(nn.Module):
    def __init__(self, num_buckets=2048, max_value=20000, out_dim=256, dropout=0.1):
        super(RawCountEncoding, self).__init__()
        self.num_buckets = num_buckets
        self.max_value = max_value
        self.out_dim = out_dim
        self.fc = nn.Sequential(
            nn.Embedding(self.num_buckets, self.out_dim), nn.Dropout(dropout)
        )

    @staticmethod
    def _rawcount_bucket(rawcount, num_buckets, max_value):
        max_exact = num_buckets // 2
        is_small = rawcount < max_exact

        val_if_large = (
            max_exact
            + (
                torch.log(rawcount / max_exact)
                / math.log(max_value / max_exact)
                * (num_buckets - max_exact)
            ).long()
        )
        val_if_large = torch.min(
            val_if_large, torch.full_like(val_if_large, num_buckets - 1)
        )

        return torch.where(is_small, rawcount, val_if_large)

    def forward(self, rawcount):
        bucket = self._rawcount_bucket(
            rawcount,
            num_buckets=self.num_buckets,
            max_value=self.max_value,
        )
        x = self.fc(bucket)
        return x


class PretrainModel(BaseModel):
    def __init__(self, pretrain=True):
        super(PretrainModel, self).__init__()
        self.pretrain = pretrain
        self.d_model = 256
        self.bins = np.linspace(0, 9.3, 65)

        self.embed_exp = nn.Sequential(nn.Linear(1, self.d_model), nn.Dropout(0.1))
        self.embed_ratio = nn.Sequential(
            nn.Embedding(21, self.d_model), nn.Dropout(0.1)
        )
        self.embed_gene = nn.Sequential(
            nn.Embedding(20002, self.d_model, padding_idx=20000), nn.Dropout(0.1)
        )
        
        self.embed_rawcount = RawCountEncoding(
            num_buckets=2048, max_value=20000, out_dim=self.d_model, dropout=0.1
        )
        self.encoder = TransformerEncoder(
            n_layer=6,
            d_model=self.d_model,
            d_key=self.d_model,
            n_head=self.d_model // 16,
            dim_feedforward=self.d_model * 4,
            dropout=0.1
        )
        # self.decoder = TransformerDecoder(
        #     n_layer=2,
        #     d_model=self.d_model,
        #     d_key=self.d_model,
        #     n_head=self.d_model // 16,
        #     dim_feedforward=self.d_model * 4,
        #     dropout=0.1,
        # )
        self.fc = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, len(self.bins)),
        )
        # if not self.pretrain:
        #     for x in self.decoder.parameters():
        #         if x.requires_grad:
        #             x.requires_grad = False
        #     for x in self.fc.parameters():
        #         if x.requires_grad:
        #             x.requires_grad = False

    def forward(self, data, in_degree_embed, out_degree_embed, mask_attn_embed, compute_loss=True):
        src = data["ds_norm"].unsqueeze(-1)
        rawcount = data["ds"]
        u_token = data["u_token"]

        cls_id = torch.ones(
            (u_token.shape[0], 1),
            dtype=u_token.dtype,
            device=u_token.device,
        )
        cls_id[:] = 20001
        cls_emb = self.embed_gene(cls_id) + self.embed_ratio(data["ratio"]) ## shape [1,1,256]

        src = (
            self.embed_exp(src)
            + self.embed_gene(u_token)
            + self.embed_rawcount(rawcount)
            + in_degree_embed
            + out_degree_embed
        )

        src = torch.cat([cls_emb, src], dim=1)
        u_token = torch.cat([cls_id, u_token], dim=1)
        mask = u_token == 20000

        cell_embs = []
        src, emb = self.encoder(src, mask, mask_attn_embed)

        if not self.pretrain:
            return src
        cell_embs.extend(emb)
        v_token = data["v_token"]
        if compute_loss:
            tgt = self.embed_gene(v_token)
            # src, tgt, emb = self.decoder(src, tgt, mask)
            cell_embs.extend(emb)
            src = self.fc(src)
            tgt = self.fc(tgt)
        else:
            tgts = []
            step = 128
            osrc = None
            for i in range(0, v_token.shape[1], step):
                tgt = self.embed_gene(v_token[:, i : i + step])
                # osrc, tgt, emb = self.decoder(src, tgt, mask)
                if i == 0:
                    cell_embs.extend(emb)
                tgt = self.fc(tgt)
                tgts.append(tgt)
            src = self.fc(osrc)
            tgt = torch.cat(tgts, dim=1)
        out = {
            "u_pred_bin": src[:, 1:, 1:],
            "v_pred_bin": tgt[..., 1:],
            "u_pred": src[:, 1:, 0],
            "v_pred": tgt[..., 0],
            "cell_embeddings": torch.stack(cell_embs),
        }

        if compute_loss:
            out.update(self._compute_loss(out, data))
            out.update(self._compute_metric(out, data))
        return out

    def _compute_loss(self, out, data):
        u_mask = data["u_token"] == 40000
        u_ce_loss = F.cross_entropy(
            out["u_pred_bin"][~u_mask], data["u_gt_bin"][~u_mask]
        )

        v_mask = data["v_token"] == 40000
        v_ce_loss = F.cross_entropy(
            out["v_pred_bin"][~v_mask], data["v_gt_bin"][~v_mask]
        )
        u_mse_loss = F.mse_loss(out["u_pred"][~u_mask], data["u_gt"][~u_mask])
        v_mse_loss = F.mse_loss(out["v_pred"][~v_mask], data["v_gt"][~v_mask])

        losses = {
            "u_ce_loss": u_ce_loss,
            "v_ce_loss": v_ce_loss,
            "u_mse_loss": u_mse_loss,
            "v_mse_loss": v_mse_loss,
        }
        losses["update_loss"] = u_ce_loss + v_ce_loss + u_mse_loss + v_mse_loss
        return losses

    def _compute_metric(self, out, data):
        return {}


class FinetuneModel(BaseModel):
    def __init__(self):
        super(FinetuneModel, self).__init__()
        self.pretrain = PretrainModel(pretrain=False)
        inplane = self.pretrain.d_model
        self.d_model = 256
        self.n_cls = 1
        self.embed_in_degree = nn.Sequential(
            nn.Embedding(30001, self.d_model, padding_idx=0)
        )
        self.embed_out_degree = nn.Sequential(
            nn.Embedding(30001, self.d_model, padding_idx=0)
        )
        self.graph_attn_bias = nn.Embedding(11, 16)
        
        self.fc = nn.Sequential(
            nn.LayerNorm(inplane),
            nn.Dropout(0.1),
            nn.Linear(inplane, inplane * 4),
            nn.ReLU(),
            nn.Linear(inplane * 4, self.n_cls),
        )

    def forward(self, data):
        in_degree = data["in_degree"]
        out_degree = data["out_degree"]
        mask_attn = data["mask_attn"]
        cls_mask1 = torch.ones(
            (mask_attn.shape[0], 1, mask_attn.shape[2]),
            dtype=mask_attn.dtype,
            device=mask_attn.device,
        )*10
        mask_attn = torch.cat([cls_mask1, mask_attn], dim=1)
        cls_mask2 = torch.ones(
            (mask_attn.shape[0], mask_attn.shape[1], 1),
            dtype=mask_attn.dtype,
            device=mask_attn.device,
        )*10
        mask_attn = torch.cat([cls_mask2, mask_attn], dim=2)
        mask_attn[mask_attn == -1] = 8
        mask_attn[mask_attn == -2] = 9
        in_degree[in_degree == -2] = 30000
        out_degree[out_degree == -2] = 30000
        in_degree_embed =  self.embed_in_degree(in_degree)
        out_degree_embed =  self.embed_out_degree(out_degree)
        mask_attn_embed = self.graph_attn_bias(mask_attn).permute(0, 3, 1, 2)

        x = self.pretrain(data, in_degree_embed, out_degree_embed, mask_attn_embed)
        x = self.fc(x[:, 0])

        out = {"pred": x}
        # out.update(self._compute_loss(out, data))
        # out.update(self._compute_metric(out, data))
        return out

    def _compute_loss(self, out, data):
        ce_loss = F.cross_entropy(out["pred"], data["perturb"])
        losses = {"ce_loss": ce_loss}
        losses["update_loss"] = ce_loss
        return losses

    def _compute_metric(self, out, data):
        def accuracy(output, target, topk=(1,)):
            maxk = max(topk)
            batch_size = target.size(0)
            _, pred = output.topk(maxk, 1, True, True)
            pred = pred.t()
            correct = pred.eq(target.view(1, -1).expand_as(pred))
            res = []

            for k in topk:
                correct_k = correct[:k].reshape(-1).float().sum(0)
                res.append(correct_k.mul_(1.0 / batch_size))
            return res

        with torch.no_grad():
            metrics = {}
            topk = [1, 5, 10, 50, 100]
            acc = accuracy(out["pred"], data["perturb"], topk)
            for x, v in zip(topk, acc):
                metrics[f"top{x}_acc"] = v
            return metrics


if __name__ == "__main__":
    import random
    from utils_ss import StepDataset
    
    def set_random_seed(seed=10):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
    
    set_random_seed(42)
    
    tdata = StepDataset(data_names=["GSE161801_IMiD_seurat_afterAnno"], data_dir="data/sc_csv", split="patient", mode="train")
    model = FinetuneModel()
    # print(model)
    
    sc_dict = tdata[0]
    print(sc_dict["u_token"].shape)
    
    o = model(sc_dict)
    print(o)
