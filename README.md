# KMVF


### Installing

Create a new conda enviorment
```
conda env create -f env.yml
conda activate gear_mcl
```

### Datasets

The datasets can be download from [here](https://doi.org/10.5281/zenodo.21715575).

KDM5-C70 [GSE104987](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE104987)

CAR-T [GSE153697](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE153697)

Toripalimab [GSE207422](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE207422)

Rituximab [GSE150930](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE150930)

### Directory

```text

data/
├── depmap_csv/
│   └── depmap_gex_tpm.csv
├── gdsc_csv/
│   └── cell_line_gex_rma.csv
│   └── gdsc_smiles.csv
│   └── GDSC2_fitted_dose_response_27Oct23.xlsx
│   └── gdsc2_rma.csv
├── tcga_gex/
│   └── tcga_gex_tpm.csv
└── ...
```
