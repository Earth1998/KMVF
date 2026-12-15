import os
import pandas as pd
import numpy as np
import scanpy as sc
import scipy.sparse as sp
from scipy.io import mmread
from scipy.stats import binom
import torch
from torch.utils.data.dataset import Dataset
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split


class SCReader:
    def __init__(self, data_names, data_dir, split):
        self.data_names = data_names
        self.data = {}
        dist_mtx = np.load("data/cell_csv/dist_matrix.npy")
        dist_genes = pd.read_csv("data/cell_csv/niche_gene.csv")["gene_name"].to_list()
        prot_af_genes = pd.read_csv("data/hgnc_csv/hgnc_af_uniprot_gene.csv")["symbol"].to_list()
        prot_genes = pd.read_csv("data/hgnc_csv/hgnc_prot_gene.csv")["symbol"].to_list()
        
        dist_missing_genes = [g for g in prot_genes if g not in dist_genes]
        prot_af_missing_genes = [g for g in prot_genes if g not in prot_af_genes]
        
        padded_dist_mtx = np.pad(dist_mtx, ((0, len(dist_missing_genes)), (0, len(dist_missing_genes))), mode="constant", constant_values=-2.0)
        np.fill_diagonal(padded_dist_mtx, 0.0)
        
        extended_dist_genes = dist_genes + dist_missing_genes
        extended_prot_af_genes = prot_af_genes + prot_af_missing_genes
        
        index_map = {g: i for i, g in enumerate(extended_dist_genes)}
        idx = [index_map[g] for g in extended_prot_af_genes]
        new_dist_mtx = padded_dist_mtx[np.ix_(idx, idx)]
        
        self.mtx = new_dist_mtx
        self.extended_genes = extended_prot_af_genes
        
        for k in data_names:
            self.data[k] = {}
            sc_mtx = mmread(os.path.join(data_dir, k, "counts.mtx")).T.tocsr()
            sc_genes = pd.read_csv(os.path.join(data_dir, k, "genes.csv"))["x"].to_list()
            sc_cells = pd.read_csv(os.path.join(data_dir, k, "barcodes.csv"))["x"].to_list()
            sc_meta = pd.read_csv(os.path.join(data_dir, k, "metadata.csv"), index_col=0).loc[sc_cells]
            
            sc_data = sc.AnnData(X=sc_mtx, obs=sc_meta, var=pd.DataFrame(index=sc_genes))
            
            sc_missing_genes = list(set(prot_genes).difference(sc_genes))
            
            if len(sc_missing_genes) > 0:
                zero_block = sp.csr_matrix((sc_data.n_obs, len(sc_missing_genes)))
                sc_missing_data = sc.AnnData(X=zero_block, obs=sc_data.obs.copy(), var=pd.DataFrame(index=sc_missing_genes))
                sc_data = sc.concat([sc_data, sc_missing_data], axis=1, join="outer", merge="same")
            sc_data = sc_data[:, sc_data.var_names.isin(extended_prot_af_genes)][:, extended_prot_af_genes]
            new_sc_data = sc_data.copy()
            new_sc_data.obs["idx"] = range(len(new_sc_data.obs))
            self.data[k]["data"] = new_sc_data
            self.data[k]["rows"] = new_sc_data.obs["idx"].to_list()
            self.data[k]["condition"] = (new_sc_data.obs["condition"] == "sensitive").astype(int).to_list()
        
        if split not in ["all", "patient"]:
            raise ValueError(
                "The split setting is not a valid type"
            )
        
        if split == "all":
            train_rows, test_rows = train_test_split(self.data[data_names[0]]["rows"], test_size=0.2, stratify=self.data[data_names[0]]["condition"])
            train_rows, val_rows = train_test_split(train_rows, test_size=0.1, stratify=np.array(self.data[data_names[0]]["condition"])[train_rows])
            self.data[data_names[0]]["train"] = train_rows
            self.data[data_names[0]]["val"] = val_rows
            self.data[data_names[0]]["test"] = test_rows
        
        elif split == "patient":
            obs_df = self.data[data_names[0]]["data"].obs.copy()
            split_dict = dict(zip(obs_df[split], obs_df["condition"]))
            group_list = [k for k, v in split_dict.items()]
            cond_list = [v for k, v in split_dict.items()]
            train_group, test_group = train_test_split(group_list, test_size=0.2, stratify=cond_list)
            train_rows = obs_df[obs_df[split].isin(train_group)]["idx"].to_list()
            test_rows = obs_df[obs_df[split].isin(test_group)]["idx"].to_list()
            train_rows, val_rows = train_test_split(train_rows, test_size=0.1, stratify=np.array(self.data[data_names[0]]["condition"])[train_rows])
            self.data[data_names[0]]["train"] = train_rows
            self.data[data_names[0]]["val"] = val_rows
            self.data[data_names[0]]["test"] = test_rows
    
    def get_file_names(self):
        return self.data_names
    
    def get_data_shape(self, name):
        data = self.data[name]["data"]
        return data.shape
    
    def get_extended_genes(self):
        return self.extended_genes
    
    def get_item(self, name, row):
        data = self.data[name]["data"]
        return data.X[row]
    
    def get_gene(self, name, cols):
        data = self.data[name]["data"]
        v = []
        for col in cols:
            v.append(data.var.index[col])
        return v
    
    def get_row_idx(self, name):
        return self.data[name]["rows"]
    
    def get_condition(self, name, row):
        cond = self.data[name]["condition"]
        return cond[row]
    
    def get_mask(self, u_cols):
        return self.mtx[u_cols][:, u_cols]


class SCDataset(Dataset):
    def __init__(self, data_names, data_dir, split, mode):
        self.mode = mode
        self.reader = SCReader(data_names, data_dir, split)
        self.scd = self.reader.get_file_names()
        
        self.gene2token = {}
        gene_list = self.reader.get_extended_genes()
        for i, g in enumerate(gene_list):
            self.gene2token[g] = i
        
        self.rows = {}
        for k in self.reader.get_file_names():
            self.rows[k] = {}
            train_rows = self.reader.data[k]["train"]
            val_rows = self.reader.data[k]["val"]
            test_rows = self.reader.data[k]["test"]
            self.rows[k]["train"] = [_ for _ in train_rows]
            self.rows[k]["val"] = [_ for _ in val_rows]
            self.rows[k]["test"] = [_ for _ in test_rows]
            
            print(f"dataset info: {k} {len(self.rows[k]["train"]), len(self.rows[k]["val"]), len(self.rows[k]["test"])}")
    
    def __len__(self):
        return len(self.rows[self.scd[0]][self.mode])
    
    def downsample(self, a, p):
        rnd = binom(a, p)
        return rnd.rvs()
    
    def get_sample(self, scd, row, aug_prob, ratio):
        scd_shape = self.reader.get_data_shape(scd)
        condition = self.reader.get_condition(scd, row)
        
        rawcount = self.reader.get_item(scd, row)
        rawcount = np.squeeze(rawcount.astype(int).toarray())
        
        if self.mode == "train":
            rawcount = self.downsample(rawcount, aug_prob)
        ds = rawcount
        # ds = self.downsample(rawcount, 1.0 / ratio)
        u_cols = np.arange(ds.shape[0])[ds > 0]
        u_genes = self.reader.get_gene(scd, u_cols)
        
        def normalize(x):
            eps = 1e-12
            x = np.log1p(x / (x.sum(axis=0) + eps) * 10000)
            return x
        
        ds_norm = normalize(ds)
        
        u_token = []
        for x in self.reader.get_gene(scd, u_cols):
            u_token.append(self.gene2token[x])
        
        return {
            "u_token": u_token,
            "ds": ds[u_cols],
            "ds_norm": ds_norm[u_cols],
            "condition": np.array([condition]),
            "mask_attn": self.reader.get_mask(u_cols),
            "index": u_cols
        }
    
    def __getitem__(self, index):
        scd = self.scd[0]
        aug_prob = np.random.random() * 0.9 + 0.1
        ratio = 5

        data = []
        mx_len = 0

        mx_token = 16 * 256

        for i in range(1024 if self.mode == "train" else 1):
            row = None
            if self.mode == "train":
                row = np.random.choice(self.rows[scd][self.mode])
            else:
                row = self.rows[scd][self.mode][index]
            sample = self.get_sample(scd, row, aug_prob, ratio)
            cur_len = len(sample["u_token"])
            if len(data) > 0 and max(mx_len, cur_len) * (len(data) + 1) > mx_token:
                break
            data.append(sample)
            mx_len = max(mx_len, cur_len)

        def _pad_fn(a, value):
            a = [np.array(_) for _ in a]
            max_shape = np.max([_.shape for _ in a], axis=0)
            na = []
            for x in a:
                pad_shape = [(0, l2 - l1) for l1, l2 in zip(x.shape, max_shape)]
                na.append(np.pad(x, pad_shape, mode="constant", constant_values=value))
            return np.stack(na)

        pad_values = {
            "u_token": 20000,
            "ds": 0,
            "ds_norm": 0.0,
            "condition": -1,
            "mask_attn": 0,
            "index": 0
        }

        ret = {}
        ret["ratio"] = np.array([ratio])
        for key in data[0].keys():
            ret[key] = _pad_fn([_[key] for _ in data], pad_values[key])
        return ret


class StepDataset(Dataset):
    def __init__(self, data_names, data_dir, split, mode):
        ds = SCDataset(data_names, data_dir, split, mode)
        self._dataset = ds
        
        adj_mtx = np.load("data/cell_csv/adj_matrix.npy")
        dist_genes = pd.read_csv("data/cell_csv/niche_gene.csv")["gene_name"].to_list()
        prot_af_genes = pd.read_csv("data/hgnc_csv/hgnc_af_uniprot_gene.csv")["symbol"].to_list()
        prot_genes = pd.read_csv("data/hgnc_csv/hgnc_prot_gene.csv")["symbol"].to_list()
        
        dist_missing_genes = [g for g in prot_genes if g not in dist_genes]
        prot_af_missing_genes = [g for g in prot_genes if g not in prot_af_genes]
        
        in_degree = adj_mtx.sum(axis=0)
        out_degree = adj_mtx.sum(axis=1)
        
        padded_in_degree = np.pad(in_degree, (0, len(dist_missing_genes)), mode="constant", constant_values=-2.0)
        padded_out_degree = np.pad(out_degree, (0, len(dist_missing_genes)), mode="constant", constant_values=-2.0)
        
        extended_dist_genes = dist_genes + dist_missing_genes
        extended_prot_af_genes = prot_af_genes + prot_af_missing_genes
        
        index_map = {g: i for i, g in enumerate(extended_dist_genes)}
        idx = [index_map[g] for g in extended_prot_af_genes]
        new_in_degree = padded_in_degree[idx]
        new_out_degree = padded_out_degree[idx]
        
        self._in_degree = new_in_degree
        self._out_degree = new_out_degree
    
    def __getitem__(self, index):
        data = self._dataset[index]
        return {
            "ratio": torch.tensor(data["ratio"]).long(),
            "u_token": torch.tensor(data["u_token"]).long(),
            "ds": torch.tensor(data["ds"]).long(),
            "ds_norm": torch.tensor(data["ds_norm"]).float(),
            "condition": torch.tensor(data["condition"]).long()[:, 0],
            "mask_attn": torch.tensor(data["mask_attn"]).long(),
            "in_degree": torch.tensor(self._in_degree[data["index"]]).long(),
            "out_degree": torch.tensor(self._out_degree[data["index"]]).long()
        }
    
    def __len__(self):
        return len(self._dataset)


class TrainSampler:
    def __init__(self):
        pass

    def __iter__(self):
        while True:
            yield np.random.randint(0, 998244353)


class ValidationSampler:
    def __init__(self, end_iter):
        self.end_iter = end_iter
        pass

    def __iter__(self):
        i = 0
        while True:
            if i == self.end_iter:
                return
            else:
                yield i
                i += 1


class StepLoader(DataLoader):
    def __init__(self, ds, sp, bs, nw, pm):
        self._dataset = ds
        self._sampler = sp
        super().__init__(
            self._dataset,
            batch_size=bs,
            sampler=self._sampler,
            num_workers=nw,
            pin_memory=pm
        )
    
    def __len__(self):
        return len(self._dataset)


if __name__ == "__main__":
    # meta = pd.read_csv("data/sc_csv/GSE161801_IMiD_seurat_afterAnno/metadata.csv", index_col=0)
    import random
    from copy import deepcopy
    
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
    print(len(tdata))
    print(tdata._dataset.mode)
    # tdata._dataset.mode = "test"
    # print(len(tdata))
    # print(tdata._dataset.mode)
    aaa = tdata[0]
    print(len(aaa))
    print(aaa)
    print(aaa["u_token"].shape)
    
    # train_loader = StepLoader(ds=tdata, sp=TrainSampler(), bs=None, nw=0, pm=False)
    # print(len(train_loader))
    # vdata = deepcopy(tdata)
    # vdata._dataset.mode = "val"
    # print(len(vdata))
    # val_loader = StepLoader(ds=vdata, sp=ValidationSampler(end_iter=len(vdata)), bs=None, nw=0, pm=False)
    # print(len(val_loader))
    # lst = []
    # for i, data in enumerate(val_loader):
    #     lst.append(i)
    #     print(i)
    # print(len(lst))
