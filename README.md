# KMVF


### Installing

Create a new conda enviorment
```
conda env create -f env.yml
conda activate gear_mcl
```

### Datasets

The datasets can be download from [here]([https://doi.org/10.5281/zenodo.21715575](https://drive.google.com/file/d/1kOfWjoQ4JygW5Y03GNK1KAaaH8OQPdhI/view?usp=drive_link)) and [here](https://drive.google.com/file/d/1A0oMa3v9wooQzIMtJp3iNn7tCODRKMqq/view?usp=sharing).  
KDM5-C70 [GSE104987](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE104987)  
CAR-T [GSE153697](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE153697)  
Toripalimab [GSE207422](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE207422)  
Rituximab [GSE150930](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE150930)  


```text
data/
├── cell_csv/
│   └── dist_matrix.npy
│   └── niche_gene.csv
├── hgnc_csv/
│   └── hgnc_af_uniprot_gene.csv
│   └── hgnc_prot_gene.csv
├── sc_csv/
│   └── barcodes.csv
│   └── counts.mtx
│   └── genes.csv
│   └── metadata.csv
├── gdsc_csv/
│   └── gdsc_smiles.csv
│   └── gdsc2_rma.csv
│   └── cell_line_gex_rma.csv
└── ...
```

### Usage

Please organize the datasets according to the data directory structure.

```text
python run.py
```


## Acknowledgement

We are grateful to the anonymous reviewers for their valuable comments and suggestions.
