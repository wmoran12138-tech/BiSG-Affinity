# BiSG-Affinity

BiSG-Affinity 使用两条链的氨基酸序列和预测单体结构估计结合亲和力。此仓库提供论文主模型的预处理代码、固定划分、训练和推理代码，以及训练好的模型权重。以下命令从仓库根目录运行，生成的文件保存在 `artifacts/`。

## 安装

按运行设备安装 PyTorch 2.6 或以上版本，再运行 `python -m pip install -r requirements.txt`。准备结构特征时需要 [DSSP](https://github.com/PDB-REDO/dssp) 的 `mkdssp`，准备序列特征时需要 [ESM-2](https://github.com/facebookresearch/esm) 的 `esm2_t33_650M_UR50D.pt` 权重。

## 数据及固定划分

`data/deduplicated_pairs.csv` 源自 Huaqing Liu 等人发布的 [PPB-Affinity](https://doi.org/10.5281/zenodo.11070823)（[原论文](https://doi.org/10.1038/s41597-024-03997-4)，公开归档的 [v5 记录](https://zenodo.org/records/14271435)采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）。该表已完成 Kd 到 pKd 的换算及重复序列对标签的中位数汇总。`data/pairs_fixed.csv` 是论文采用的训练、验证和测试划分，分别包含 3,475、494 和 993 对样本。`data/mmseqs90_cluster.tsv` 记录划分使用的序列簇，聚类采用 90% 序列一致性和 80% 双侧覆盖。

以下命令从去重表筛选单链配对，并重建固定划分。此处扫描随包的 `data/` 目录即可生成配对表和待预测的序列文件 `artifacts/input_manifests/missing_proteins.fasta`。

```sh
python code/filter_single_chain.py --input data/deduplicated_pairs.csv --output artifacts/single_chain_pKd.csv
python code/build_single_chain_inputs.py --source artifacts/single_chain_pKd.csv --pdb-root data --output artifacts/input_manifests
python code/make_ppi_split.py --input artifacts/input_manifests/pairs.csv --homology-clusters data/mmseqs90_cluster.tsv --output artifacts/pairs_fixed.csv --report artifacts/split.json
```

## 特征准备

用 [ColabFold](https://github.com/sokrypton/ColabFold) 的 AlphaFold2-pTM 单体模式对待预测序列生成 PDB 文件。保留 FASTA 中的 `SEQ_` 标识，并将各序列的首选 `*unrelaxed_rank_001*.pdb` 输出放入同一个目录或其子目录。将下例中的 PDB 目录和 ESM-2 权重路径替换为本地实际路径。

```sh
python code/build_single_chain_inputs.py --source artifacts/single_chain_pKd.csv --pdb-root path/to/colabfold_results --output artifacts/structure_manifests --require-complete
python code/pipeline.py prepare --proteins artifacts/structure_manifests/proteins.csv --features artifacts/features --esm-weights path/to/esm2_t33_650M_UR50D.pt --radius 10 --esm-window 1022 --esm-overlap 128 --device cuda
```

`prepare` 生成 1,280 维 ESM-2 残基嵌入、21 维残基几何特征和 10 Å Cα 空间图。全量 PDB 和特征缓存需另行准备。重新预测得到的结构和特征可能与论文运行时的历史资产不同。

## 训练、推理和评估

`code/model.py` 定义 BiSG-Affinity。`train_paper.py` 启动论文训练流程，采用 AdamW、150 轮、有效批大小 64、微批大小 16，选取验证集 MSE 最低的检查点。

```sh
python code/train_paper.py --pairs data/pairs_fixed.csv --features artifacts/features --output artifacts/train
python code/pipeline.py test --pairs data/pairs_fixed.csv --features artifacts/features --checkpoint artifacts/train/best.pt --output artifacts/test --batch-size 16 --device cuda
```

`test` 输出测试集逐条预测和评价指标，包括 RMSE、MAE、Pearson、Spearman 和 CI。用随包的 `weights/best.pt` 运行论文原检查点的 `test` 时，需要提供与该检查点绑定的原始完整特征缓存。使用自备特征对指定配对做推理时，使用 `predict`。

```sh
python code/pipeline.py predict --pairs path/to/new_pairs.csv --features artifacts/features --checkpoint weights/best.pt --output artifacts/predictions.csv --device auto
```

推理表至少应包含 `sample_id`、`protein_a` 和 `protein_b` 三列，两条链的 ID 应存在于所用特征目录中。提供 `label` 列时，`predict` 同时计算评价指标。
