# 开源数据获取与落盘指南（EnviroCardioAtlas / CardioExposome）

本指南列出 5 个阶段所需的全部公开权威数据源、官方下载入口与本地放置路径。把文件放入指定目录后，运行 `python scripts/run_stage1_pipeline.py` 即可自动完成清洗、轴级聚合与防泄漏切分。

---

## 一、阶段 1：4 层 14 轴训练与基准数据集

### 1. ChEMBL 定量电生理 + 神经体液受体（自动 API 抓取）
- **覆盖靶点（6 个，含定量 $\text{IC}_{50}/K_i$）**：
  - 第 1 层电生理：`CHEMBL240` (hERG)、`CHEMBL1980` (Nav1.5)、`CHEMBL1940` (Cav1.2)
  - 第 3 层神经体液/血压：`CHEMBL213` (ADRB1)、`CHEMBL210` (ADRB2)、`CHEMBL227` (AGTR1)
- **自动抓取命令**：
  ```bash
  python scripts/run_stage1_pipeline.py --sources chembl
  ```
- **落盘位置**：`data/raw/chembl/chembl_*.csv`（支持断点续传，每个靶点单独缓存）。

### 2. TDC hERG 分类基准（云端或本机装 `PyTDC` 后自动抓取）
- **包含**：`hERG`、`hERG_Karim`
- **命令**：
  ```bash
  pip install PyTDC pyarrow
  python scripts/run_stage1_pipeline.py --sources tdc
  ```

### 3. FDA DICTrank 人类临床心脏毒性分级
- **官方入口**：搜索或访问 US FDA NCTR **DICTrank Dataset** 页面（`https://www.fda.gov/science-research/liver-toxicity-knowledge-base-ltkb/drug-induced-cardiotoxicity-rank-dictrank-dataset`）下载官方 Excel 表格。
- **落盘位置**：`data/raw/dictrank/fda_dictrank.xlsx`（或转为 `.csv`）。

### 4. EPA ToxCast / Tox21 / BioMAP / 斑马鱼发育心脏毒性（核心环境机制层）
- **官方入口**：
  - **EPA CompTox / ToxCast `invitrodb` Summary Tables**（推荐直接下载 `invitrodb` v4.1+ 的 `mc5` / `assay_summary` 导出表，或通过 CompTox Batch Search 导出）：`https://www.epa.gov/comptox-tools/exploring-toxcast-data`
  - **斑马鱼高通量发育毒性（Tanguay Lab）**：在 ToxCast `invitrodb` 中直接包含 `Tanguay_ZF_120hpf_PE`（心包水肿）、`YSE` 等 Assay；也可从 CompTox / 文献附表下载。
- **落盘位置**：将 CSV 文件放入 `data/raw/toxcast/`。
- **最小必需列**（代码自动模糊匹配列名）：
  - `smiles`（或 `QS_SMILES` / `SMILES`）
  - `assay_name`（或 `aenm` / `assay_component_endpoint_name`）
  - `hitc`（0/1 活性判定）
  - `ac50`（单位 $\mu\text{M}$）或 `modl_ga`（$\log_{10}(\mu\text{M})$，代码会自动识别并做 $10^{\text{modl\_ga}}$ 转换）
- **自动映射的机制轴**：见 [stage1_config.yaml](file:///d:/心脏毒理预测/configs/stage1_config.yaml) 中的 `toxcast.endpoint_assay_patterns`（覆盖线粒体、氧化应激、钙信号、内质网应激/凋亡、BioMAP 血管内皮、NF-κB/炎症纤维化、AhR、PPAR/LXR/FXR、肾上腺素/血管紧张素 GPCR 及斑马鱼心脏发育）。

---

## 二、阶段 2：高频环境母体与现实世界质谱检出库（用于 `InChIKey-14` 碰撞）

请统一存入 `data/raw/screening/`：

| 数据集 | 核心用途 | 官方获取入口 |
| :--- | :--- | :--- |
| **NORMAN SusDat** | 欧洲高关注环境污染物（含母体 + 已知转化产物） | `https://www.norman-network.com/nds/SLE/`（下载 SusDat CSV） |
| **EPA CompTox (DSSTox)** | 环境化学大库 + ExpoCast (SEEM3) 暴露量预测 | `https://www.epa.gov/comptox-tools/downloadable-computational-toxicology-data` |
| **Blood Exposome** | 人类血液中真实文献检出的化学物（高频暴露母体 + 现实碰撞锚点） | `https://bloodexposome.org/` |
| **MassBank / GNPS** | 真实高分辨质谱（HRMS）检出库，用于 `InChIKey-14` 碰撞 | `https://massbank.eu/` / `https://gnps.ucsd.edu/` |
| **GCI-TPs (ZeroPM, 2026)** | 开源全球化学清单环境转化产物图谱（可作环境 TP 补充对照） | `https://gcitps.lcsb.uni.lu/` |

---

## 三、阶段 3 & 4：ADME 预测与 IVIVE 工具链（建议部署在云端 Linux / 4090）

- **BioTransformer 4.0 / 3.0**（需要 Java 11+）：用于生成 1 步人体 CYP450 代谢物与环境降解产物。
- **OPERA**（开源命令行版，NIH/NICEATM）：批量预测新生成转化产物的 $Cl_{\text{int}}$、$f_{\text{up}}$、$\log P$、$\text{p}K_a$。
- **R + `httk` 包**（`install.packages("httk")`）：用于 Armitage 体外游离浓度校正（`armitage_eval`）与 Monte Carlo 群体变异 AED 换算。

---

## 四、阶段 5：NHANES 前瞻性人群队列数据

- **暴露生物监测与协变量（XPT 文件）**：CDC NHANES 官方门户 `https://wwwn.cdc.gov/nchs/nhanes/`（建议 1999–2018 多周期合并，下载 `DEMO`、`BMX`、`SMQ`、`DIQ`、`BPQ`、`BIOPRO` [算 eGFR]、`ALB_CR` [尿肌酐] 及 `PFAS` / `PAH` / `PHTHTE` / `EPHPP` / `OPD` 等暴露模块）。
- **前瞻性心血管死亡随访（NDI Linked Mortality Files）**：CDC NCHS `https://www.cdc.gov/nchs/data-linkage/mortality-public.htm`（提取 `MORTSTAT`、`UCOD_LEADING` [心血管死亡]、`PERMTH_EXM` 随访月数，主分析强制执行 2 年 Lag 排除因果倒置）。
