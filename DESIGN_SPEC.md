# 技术规范书（Design Specification）：人类环境心脏毒物全景图谱（思路 B）

本文档固化项目 5 个阶段的核心数据协议与 **4+1 防雷硬性约束**，确保所有代码模块前后无缝衔接、经得起顶刊审稿检验。

---

## 核心硬性约束（4+1 避坑协议）

### 约束 1：分类 + 定量回归双轨输出（服务于 IVIVE）
- **问题**：纯二分类概率无法换算人类等效日摄入量（AED）。
- **规范**：
  - 所有体外电生理（hERG / Nav1.5 / Cav1.2）和细胞/线粒体（ToxCast / Tox21）终点**必须保留定量浓度**，统一换算为：
    - `ac50_uM`（单位：$\mu\text{M}$）
    - `p_activity = -log10(ac50_uM * 1e-6)`（即 $\text{pIC}_{50} / \text{pAC}_{50}$）
  - 体外名义浓度喂给 `httk` 前，需支持通过 `httk::armitage_eval` 校正为游离浓度（特别针对高 $\log P$ 疏水环境污染物）。

### 约束 2：HTTK ADME 全覆盖与不确定性传递
- **问题**：`httk` 内置实测表仅覆盖 ~1,000–2,000 种化合物；内置 QSPR（如 `dawson2021`）为针对已知 CompTox 化合物的预计算表，无法直接覆盖新生成的转化产物（TPs）。
- **规范**：
  - 使用开源 **OPERA**（命令行版）或统一 ADME QSAR 模型为全部母体与 TPs 批量预测：$Cl_{\text{int}}$、$f_{\text{up}}$、$\log P$、$\text{p}K_a$、MW，通过 `httk::add_chemtable()` 注入。
  - 开启 `httk` Monte Carlo 模拟输出 AED 的 `P5 / P50 / P95` 置信区间。
  - 对 `is_pfas_candidate == True` 的化合物显式打标，阶段 4 单独做 PFAS PBK 敏感性校准（避免常规三室模型低估长链 PFAS 肾重吸收）。

### 约束 3：转化产物防爆炸与 `InChIKey-14` 现实世界碰撞
- **问题**：2–3 步无约束生成导致组合爆炸与大量虚拟假分子；27 位完整 InChIKey 匹配会因立体构型缺失漏掉大量真实质谱检出产物。
- **规范**：
  - 全库母体限制为 **1 步高概率反应**（BioTransformer 3.0 CYP450 / 环境降解 + SyGMa / CTS 规则）；仅对高频暴露母体（Blood Exposome / 饮用水 Top 2,000）定向开放高置信度 2 步氧化路径（如 芳烃 → 酚 → 醌）。
  - 所有产物均以 **14 位骨架连接层 `inchikey14`** 与 NORMAN SusDat、Blood Exposome、MassBank、GNPS 碰撞，输出 `ms_detected_flag` 和来源证据列表。

### 约束 4：NHANES 与湿实验的清晰分工（不跨基质硬比母体 vs. 代谢物）
- **NHANES 队列**：用于验证“AI 定量心毒预测 + 暴露负荷”构成的个体环境心血管毒物负荷指数在真实人群中预测前瞻性 CVD 死亡率的临床效度；核心聚焦于（1）**机制轴归因拆解**（WQS / g-computation 揭示血管内皮 vs. 线粒体 vs. 炎症轴主导贡献）与（2）**尿液代谢物组合负荷的独立前瞻性预测力**（避免把血清母体群与尿液代谢物群跨基质/跨化学类别硬比）。
- **湿实验（斑马鱼 / hiPSC-CM / HUVEC）**：针对 NHANES 未监测的全新高风险隐形转化产物（Top 5–8 对 `Parent vs. TP`），做因果闭环验证。

### 约束 5：环境 TP 与人体肝代谢物严格分流算 BER（防重复计算首过效应）
1. **环境转化产物（外部经口摄入）**：走标准口服 `httk` AED，对比实测监测浓度（NORMAN EMPODAT / 文献）或 `母体 ExpoCast × 环境转化系数敏感性区间 [1%, 10%, 50%]`。
2. **人体肝代谢物（肝脏体内直接生成）**：不走口服 `httk`，直接按稳态质量守恒公式结合母体摄入量、吸收率、代谢转化分数 $f_m$ 与代谢物自身系统清除率 $Cl_{\text{total, TP}}$、游离分数 $f_{\text{up, TP}}$ 计算体内稳态游离浓度 $C_{\text{ss, free, TP}}$，直接与 Armitage 校正后的体外游离起始浓度 $C_{\text{POD, free}}$ 比对算 $\text{BER} = C_{\text{POD, free}} / C_{\text{ss, free, TP}}$。

---

## 阶段 1 数据集统一 Schema

### 1. 化合物主表 (`compounds_master.parquet`)
| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `inchikey14` | str | 主聚合键（14 位骨架连接层，用于去重、防泄漏与质谱碰撞） |
| `inchikey` | str | 27 位标准 InChIKey |
| `canonical_smiles` | str | RDKit 标准化同分异构 SMILES |
| `flat_smiles` | str | 去除立体构型的规范 SMILES |
| `murcko_scaffold` | str | Bemis-Murcko 化学骨架 SMILES |
| `domain` | str | `drug` / `environmental` / `dual` / `unknown` |
| `is_pfas_candidate` | bool | 是否含全氟烷基片段（阶段 4 PBK 特殊处理标记） |
| `has_metal` | bool | 是否含金属元素（另表留存供金属心毒讨论，不混入纯有机 QSAR） |
| `mw`, `logp`, `tpsa`, `hbd`, `hba` | float | 基础理化描述符 |

### 2. 多任务终点表 (`cardiotox_multitask.parquet`) — 4 层 14 轴全景架构
按“机制轴（Axis）”而非单 Assay 建列（同一轴内先做 **同 Assay 内部冲突清洗**，再做 **跨 Assay 轴级聚合**，默认取最敏感活性浓度 `max(pAC50)` / `min(AC50)`，兼顾生物学完备性与训练矩阵稠密性）：

- **第 1 层｜电生理层（心律失常）**：`herg` (`CHEMBL240`), `nav15` (`CHEMBL1980`), `cav12` (`CHEMBL1940`)（各含 `_pic50` 回归 + `_class` 分类）
- **第 2 层｜心肌细胞损伤层（结构与能量）**：`mito_mmp`（线粒体膜电位）, `oxidative_stress`（氧化应激 ARE/Nrf2）, `ca_signaling`（钙稳态）, `er_stress_apoptosis`（内质网应激与凋亡：Casp3/7, p53, XBP1/CHOP）
- **第 3 层｜血管与系统调控层（动脉硬化/高血压/心衰）**：`vascular_endothelial`（BioMAP 冠状动脉平滑肌与内皮 VCAM-1/ICAM-1/uPAR）, `inflammation_fibrosis`（NF-$\kappa$B, AP-1, IL-6/TNF-$\alpha$/MMP）, `ahr`（芳烃受体）, `ppar_lxr_fxr`（PPAR/LXR/FXR 胆固醇与脂质稳态轴）, `neurohumoral`（$\beta_1/\beta_2$-肾上腺素受体 ADRB1/2 + 血管紧张素受体 AGTR1）
- **第 4 层｜体内与临床金标准层**：`zebrafish_cardio`（斑马鱼发育心脏毒性）, `dictrank`（FDA 人类临床心脏毒性分级 `dictrank_class`, `dictrank_severity`）

### 3. 防泄漏切分审计要求 (`split_audit_report.json`)
- **Internal Murcko Scaffold Split (80/10/10)**：Train / Val / Test 之间 `inchikey14` 重叠率 = `0`，`murcko_scaffold` 重叠率 = `0`。
- **Drug → Environmental OOD Split**：
  - Train / Val 仅含纯 `drug` 分子（严禁混入 `dual` 分子）。
  - OOD Test 仅含纯 `environmental` 分子，且其 `inchikey14` 与 `murcko_scaffold` 均与 Train/Val 零重叠。
  - 自动统计 OOD Test 到 Train 的最近邻 Morgan Tanimoto 相似度分布（用于论文 Figure 1 化学空间漂移可视化）。
