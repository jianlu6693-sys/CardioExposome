# 总体研究方案：人类环境心血管暴露组与隐形转化产物全景图谱（EnviroCardioAtlas / CardioExposome）

> **命名提示**：经查新，英国商业公司 InoCardia 已将 `CardioToxome` 用作商业药物心脏安全平台名称。为避免投稿 *Nature* 系列期刊时发生重名冲突，建议论文与开源平台正式定名为 **`CardioExposome`** 或 **`EnviroCardioAtlas`**（暂用名）。

---

## 一、全球查新与原创性定位（2024–2026 文献比对）

| 现有最接近研究 | 发表平台 / 年份 | 它们做了什么 | 我们的核心差异与不可替代性 |
| :--- | :--- | :--- | :--- |
| **GCI-TPs** (ZeroPM / Schymanski & Wishart) | *ES&T* (2025–2026) | 用 BioTransformer 4.0 生成全球化学清单环境转化产物，接入 NORMAN-SLE 筛查持久性/迁移性/泛生态毒性（PMT/vPvM） | 不涉及人类心血管毒性、无多机制定量 $\text{pAC}_{50}$ 模型、无人体 IVIVE/BER 风险换算、无 NHANES 队列与心脏湿实验（**可作为我们阶段 2 的补充环境 TP 来源，同时由我们补齐人体 CYP450 代谢活化**） |
| **G.AI.A** | *JCIM* (2026) | SyGMa 生成药物转化产物 + ML 预测水生生态毒性（$LC_{50}$）与 BCF | 纯水生生态视角，与人类心血管机制、PBK/IVIVE 及人群队列无关 |
| **ToxCast / BioMAP + HTTK + NHANES 既有工作** | *EHP* / *Toxicol Sci* / EPA | 用实验室已测的几百种已知母体化合物算体外-体内暴露比（BER）或与 NHANES 暴露水平对照 | 仅限已有实验数据的少量母体，无跨尺度 OOD 定量 AI 预测器、未触及数十万转化产物暗物质、未与 NHANES 前瞻性 NDI 心血管死亡率做生存分析 |
| **DICTrank / hERG 多模态 AI** | *Nature Comm* / *JCIM* (2024–2025) | 用药物数据预测临床 DICT 或 hERG 阻断 | 局限于药物化学空间，未解决 Drug → Environmental 机制漂移，无暴露量/毒代动力学和人群验证 |

**查新结论**：单点工具各有先例，但**“4 层 14 轴跨尺度心血管定量 AI + 化学暗物质净风险跃升（$\Delta\text{pAC}_{50}$ & $\text{BER}_{\text{TP}} < \text{BER}_{\text{parent}}$）+ NHANES 前瞻性心血管死亡率队列验证 + `Parent vs. TP` 斑马鱼/hiPSC-CM 湿实验闭环”五步端到端体系目前全球尚无已发表研究完成**，原创性与顶刊叙事完整度极高。

---

## 二、全文主线逻辑与 5 张核心主图（Figure 1–5）

> **一句话主线**：现有监管只测母体且过度依赖药物 hERG 模型（痛点） → 打造 4 层 14 轴跨尺度定量模型并证明跨域可靠（Figure 1） → 横扫环境与代谢“化学暗物质”揪出内在毒性跃升分子（Figure 2） → 耦合毒代动力学与真实暴露锁定“净风险跃升”高危清单（Figure 3） → 在 NHANES 前瞻性人群队列证实心血管死亡风险与主导机制轴（Figure 4） → 购置标准品做斑马鱼/hiPSC-CM `母体 vs. 转化产物` 湿实验锁死因果（Figure 5）。

---

## 三、五步详细落地技术方案

### 第一步：建库与炼模型（对应 Figure 1 — 证明工具跨域可靠）

1. **4 层 14 轴全景数据构建（`src/stage1_data/`）**
   - **第 1 层｜电生理层**：ChEMBL + TDC（`herg`, `nav15`, `cav12` 定量 $\text{pIC}_{50}$ + 分类）。
   - **第 2 层｜心肌细胞损伤层**：ToxCast / Tox21（`mito_mmp`, `oxidative_stress`, `ca_signaling`, `er_stress_apoptosis` [Casp3/7, p53, XBP1/CHOP] 定量 $\text{pAC}_{50}$ + 分类）。
   - **第 3 层｜血管与系统调控层**：ToxCast BioMAP + Tox21 + ChEMBL（`vascular_endothelial` [BSK_3C/4H/CASM3C VCAM-1/ICAM-1/uPAR], `inflammation_fibrosis` [NF-κB, AP-1, IL-6/TNF-α/MMP], `ahr`, `ppar_lxr_fxr`, `neurohumoral` [ADRB1 `CHEMBL213`, ADRB2 `CHEMBL210`, AGTR1 `CHEMBL227`]）。
   - **第 4 层｜体内与临床金标准层**：ToxCast 斑马鱼发育心脏毒性（`zebrafish_cardio`）+ FDA `DICTrank`。
   - **两步式清洗、细胞毒性爆发过滤与轴级聚合规则**：
     - **ToxCast 细胞毒性爆发（Cytotoxicity Burst）过滤**：针对特异性机制轴（`vascular_endothelial`, `inflammation_fibrosis`, `ahr`, `ppar_lxr_fxr`, `neurohumoral`, `mito_mmp`, `oxidative_stress`, `ca_signaling`），引入 EPA 官方细胞毒性特异性阈值（`Z-score ≥ 3.0` 或 `AC50 < cytotox_lower_bound`）；仅在细胞死亡爆发区才激活的记录标记为非特异性细胞毒并剔除（`er_stress_apoptosis` 等细胞死亡相关轴单列豁免与审计），防止模型把“血管内皮激活”错学成“高浓度毒死细胞”。
     - **Step A（同 Assay 内部冲突清洗）**：按 `(inchikey14, assay_id)` 去重；二分类按权威度裁决，连续值剔除**同 Assay 重复测量冲突**（标准差或极差 $> 1.0$ log 单位，术语用 *replicate discrepancy/conflict*，避免与“活性悬崖 activity cliff”混淆）。
     - **Step B（跨 Assay 轴级聚合）**：同一机制轴内多个互补 Assay 取最敏感浓度（`max(pAC50)` / `min(AC50)`）合并为单轴标签，控制矩阵稀疏度。
   - **含金属分子处理**：`has_metal == True` 单独归档至 `organometallic_registry`，不混入有机 QSAR 训练集并在 Supplementary 专门讨论。

2. **两套零泄漏严格切分**
   - **内部 Murcko 骨架切分（80/10/10）**：确保 Train/Val/Test 之间 `inchikey14` 与 `murcko_scaffold` 零重叠。
   - **纯药物 → 纯环境 OOD 切分**：Train/Val 仅含纯 `drug` 分子，Test 仅含纯 `environmental` 分子（严禁 `dual` 分子及骨架重叠分子混入），首先量化暴露“纯药物 hERG 模型在环境污染物上的灾难性失效”。

3. **混合双流模型与保形不确定性（云端 RTX 4090）**
   - **Baseline**：Morgan 指纹 + RDKit 全局理化描述符 → XGBoost / LightGBM（各轴分类 AUROC/PR-AUC + 回归 RMSE/$R^2$）。
   - **核心双流多任务网络**：Chemprop v2 (D-MPNN 分子图表示) 拼接 RDKit 全局理化描述符（捕捉疏水性、卤代度、表面积等非特异性膜扰动特征），采用 **4 层分支解耦头**（防止药物电生理任务对环境血管/线粒体任务产生负迁移）；损失函数为 Masked BCE（分类）+ Masked Huber Loss（回归 $\text{pAC}_{50}$）。
   - **不确定性量化与集成**：在验证集上施加 **Split Conformal Prediction（保形预测）**，输出带严格覆盖率保证（如 90% 置信区间）的 $\text{pAC}_{50}$ 预测区间，并评估“深度双流 + XGBoost 集成”对 OOD 精度的提升。

---

### 第二步：扫“化学暗物质”（对应 Figure 2 — 发现隐形毒物）

1. **高频环境母体筛选**
   - 从 EPA CompTox (DSSTox)、NORMAN SusDat 与 Blood Exposome 锁定 **2 万–5 万个高人类暴露相关性母体**（水体高频检出物、消费品/塑料/轮胎添加剂、PFAS、阻燃剂、农药、个人护理品）。
2. **受控转化产物（TPs）生成**
   - 主体采用 **BioTransformer 4.0 / 3.0**（CYP450 人体肝代谢 + 环境微生物）及 **SyGMa / EPA CTS**（水处理氯化、臭氧氧化、光解/水解），严格限制 **1 步高概率反应**防止组合爆炸；
   - 对高频暴露核心子集（如 Blood Exposome / 饮用水 Top 2,000）定向开放 **2 步高置信度氧化反应**（如芳烃 → 酚 → 醌、环氧化）；并可与开源 **GCI-TPs** 互补比对。
3. **现实世界存在性碰撞（`InChIKey-14`）**
   - 将全部生成的 TPs 转为 **14 位连接层 `InChIKey-14`**（避免因质谱立体构型缺失漏检），与 **NORMAN SusDat、Blood Exposome、MassBank、GNPS** 碰撞，标定 `ms_detected_flag` 现实检出证据。
4. **内在毒性跃升扫描（$\Delta\text{pAC}_{50} > 1.0$）**
   - 用第一步双流模型对全部母体与 TPs 做全量推断（仅保留 Conformal 置信区间宽度合格、位于适用域内的预测）；
   - 筛选任一核心轴上满足 $\Delta\text{pAC}_{50} = \text{pAC}_{50,\text{TP}} - \text{pAC}_{50,\text{parent}} > 1.0$（活性飙升 $\ge 10$ 倍）且母体低毒的配对；
   - 用子结构归因（匹配反应前后新增官能团与原子级贡献差值）系统总结最高危的致心毒转化反应图谱（如氧化成醌、环氧化、氯化、脱烷基等）。

---

### 第三步：从“有毒”算到“有风险”（对应 Figure 3 — 净风险跃升与 BER 图谱）

1. **稳健体外起始点（Robust $\text{POD}_{\text{in vitro}}$）**
   - 仅保留 Conformal 适用域内的机制轴预测结果；对每个分子取**第 2 敏感轴浓度（或有效轴的第 5 百分位浓度）**作为 $\text{POD}_{\text{in vitro}}$（单位：$\mu\text{M}$），从机制上杜绝单轴模型假阳性主导风险排序。
2. **全量 ADME 补全 + 分流式 HTTK IVIVE（严格区分环境 TP 与人体肝代谢物）**
   - 用开源 **OPERA** 命令行工具批量预测全部母体与 TPs 的肝固有清除率（$Cl_{\text{int}}$）、血浆蛋白未结合分数（$f_{\text{up}}$）、$\log P$、$\text{p}K_a$、MW，通过 `httk::add_chemtable()` 注入；
   - **Armitage 体外自由浓度校正（`armitage_eval`）**：消除强疏水环境污染物在体外培养体系中的塑料/血清非特异性结合偏差，得到体外游离起始浓度 $C_{\text{POD, free}}$；
   - **双轨分流计算 BER（严禁对人体肝代谢物重复套用口服吸收与首过效应！）**：
     - **轨道 A｜环境转化产物（水消毒/光解/微生物，经口外部摄入）**：走标准口服 `httk` Monte Carlo 3-compartment / PBTK 模型计算人类等效日摄入量 $\text{AED}$ 分布（`P5/P50/P95`），与外部暴露（优先 NORMAN EMPODAT/实测浓度，无监测值时用 `母体 ExpoCast × 环境转化系数敏感性区间 [1%, 10%, 50%]`）比对计算 $\text{BER} = \text{AED}_{P5} / \text{Exposure}_{P95}$；
     - **轨道 B｜人体肝代谢物（母体经肝代谢在体内直接生成）**：绕过口服吸收与首过清除，直接采用稳态质量守恒毒代公式结合母体摄入量、吸收率、代谢转化分数 $f_m$ 区间与代谢物自身系统清除率 $Cl_{\text{total, TP}}$、游离分数 $f_{\text{up, TP}}$ 估算体内稳态游离血浆浓度 $C_{\text{ss, free, TP}}$，直接与体外游离起始浓度比对计算 $\text{BER} = C_{\text{POD, free}} / C_{\text{ss, free, TP}}$；
   - 对 `is_pfas_candidate == True` 单独执行 PFAS 专用 PBK 敏感性校准。
3. **“净风险跃升”判定**
   - **核心筛选条件**：同时满足**内在活性跃升**（$\Delta\text{pAC}_{50} > 1.0$）且**净风险跃升**（$\text{BER}_{\text{TP}} < \text{BER}_{\text{parent}}$，即毒性增幅未被体内更快清除抵消）的分子，构成全球高危环境心脏毒物优先清单（Top 50）。

---

### 第四步：NHANES 人群队列大考（对应 Figure 4 — 流行病学实锤）

1. **队列数据与暴露标准化**
   - 整合美国 CDC **NHANES** 多周期数据（如 1999–2018，含血清 PFAS/有机氯/溴代阻燃剂 + 尿液 OH-PAHs / 邻苯二甲酸酯单酯 / 酚类 / 有机磷代谢物）并链接 **NDI（National Death Index）** 前瞻性死亡随访数据。
2. **基于机制轴的负荷指数构造（Concentration Addition）**
   - **血清实测物**：直接计算危害商 $\text{HQ}_{i,k} = C_{\text{serum}, i} / C_{\text{free}, i, k}$（实测血浆摩尔浓度 / 模型预测该化合物在第 $k$ 机制轴的游离活性浓度，绕过体外-体内外推的额外药代误差！）。
   - **尿液代谢物**：按现代流行病学黄金标准（O'Brien 协变量校正法），**将 $\log(\text{尿肌酐})$ 作为协变量直接纳入回归模型**（同时在敏感性分析中报告传统“浓度/肌酐”比值法，避免肌酐作为碰撞因子引入偏倚）。
   - 按**浓度相加（CA）**原则，先合成每条机制轴的亚负荷得分（如 `Vascular_Burden`, `Mito_Burden`, `Inflam_Burden`），再合成总 **`CardioExposome Burden Score`**。
3. **前瞻性复杂抽样加权 Cox 比例风险回归**
   - **主结局**：前瞻性心血管疾病死亡率（Prospective CVD Mortality, ICD-10 I00–I09, I11, I13, I20–I51, I60–I69）；次结局：全因死亡率与心肌/炎症生物标志物（高敏肌钙蛋白 hs-cTnT、hs-CRP、血压、血脂）。
   - **严格混杂与反向因果控制**：纳入 NHANES 抽样权重（WTMEC / WTSA）、分层（SDMVSTRA）和聚类（SDMVPSU）；强制校正年龄、性别、种族、吸烟、饮酒、BMI、贫困收入比（PIR）、受教育程度、糖尿病、高血压用药及 **eGFR（肾小球滤过率）**；**强制执行“剔除入组后前 2 年死亡样本”的 Lag 敏感性分析**堵死因果倒置质疑。
   - **核心分析亮点（不跨基质/跨化学类别硬比“血清母体 vs. 尿液代谢物”）**：
     1. **机制轴归因拆解**：用加权分位数和（WQS）/ g-computation 定量拆解各机制轴（如血管内皮轴 vs. 线粒体轴 vs. 炎症纤维化轴 vs. 电生理轴）对人群前瞻性 CVD 死亡率的主导贡献；
     2. **尿液代谢物负荷的独立预测力**：独立评估尿液生物转化产物组合（OH-PAHs、邻苯二甲酸酯单酯、有机磷 DAPs 等）的心血管毒物负荷，证明仅凭尿液代谢物谱即可独立且显著预测人群前瞻性 CVD 死亡风险。

---

### 第五步：购买标准品做湿实验因果闭环（对应 Figure 5 — 锁死因果）

1. **极高命中率的候选配对筛选（Top 5–8 对 `Parent vs. TP`）**
   - 筛选漏斗：① 在质谱库中已有真实环境/人体检出证据（`ms_detected_flag == True`）；② 预测为高置信度“净风险跃升”（$\Delta\text{pAC}_{50} > 1.0$ 且 $\text{BER}_{\text{TP}} < \text{BER}_{\text{parent}}$）；③ PubMed/文献中**从未报道过该 TP 的心脏毒性**；④ 母体与转化产物均可在商业试剂库（Sigma/TRC/Macklin/Aladdin）购得高纯度标准品。
2. **双平台对照验证实验设计（梯度浓度覆盖预测 $\text{AC}_{50}$ 与近暴露浓度）**
   - **体内发育与功能表型（斑马鱼胚胎 48–120 hpf，周期 2–3 周）**：同浓度梯度平行暴露 `母体 vs. TP vs. 溶剂对照`，定量测定心率、心包水肿面积（PE）、房室间距（SV-BA 距离）、心室缩短分数（FS）及心脏荧光转基因（*Tg(myl7:GFP)*）形态畸形率。
   - **人类细胞与机制验证（hiPSC-CM 人源心肌细胞 ± HUVEC 血管内皮细胞）**：
     - 根据模型预测的主导机制轴定向验证：线粒体膜电位（JC-1 / TMRM）、细胞内 ROS、钙瞬变（Fluo-4 AM）、凋亡（Caspase-3/7）或微电极阵列（MEA 场电位时程 FPDc）；若预测主轴为血管内皮轴，加测 HUVEC 的 VCAM-1/ICAM-1 表达与单核细胞黏附。
   - **预期结果**：在 3–5 对以上全新分子对中，直接给出剂量-效应曲线，实锤“**同等浓度下母体无显著损伤，而其环境/代谢转化产物引发显著心肌/血管损伤**”，完成整篇 *Nature* 级论文的最终因果闭环。

---

## 四、里程碑时间线（20–24 周冲刺节奏）

| 阶段 | 周期 | 核心产出物（可直接出图） |
| :--- | :--- | :--- |
| **Phase 1：数据与双流模型** | 第 1–5 周 | 4 层 14 轴黄金库、零泄漏审计报告、XGBoost Baseline + 云端 4090 双流多任务 + Conformal 校准模型（**Figure 1**） |
| **Phase 2：化学暗物质扫描** | 第 6–9 周 | 转化产物图谱、`InChIKey-14` 质谱检出碰撞库、$\Delta\text{pAC}_{50}$ 跃升反应图谱（**Figure 2**） |
| **Phase 3：IVIVE 与净风险 BER** | 第 10–13 周 | OPERA ADME 全库预测、`httk` Armitage+MC AED、全球 Top 50 净风险跃升清单（**Figure 3**） |
| **Phase 4：NHANES 人群大考** | 第 14–17 周 | 加权前瞻性 Cox 生存分析、2 年 Lag 敏感性分析、各机制轴死亡归因分解（**Figure 4**） |
| **Phase 5：湿实验与成稿** | 第 18–24 周 | Top 5–8 对标准品斑马鱼 + hiPSC-CM/HUVEC 验证（**Figure 5**）+ 投稿 |
