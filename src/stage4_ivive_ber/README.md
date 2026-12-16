# Stage 4: Toxicity Amplification ($\Delta\text{Tox}$), OPERA ADME & Split-Route HTTK IVIVE / BER

## 待实现模块规划
1. `scan_toxicity_amplification.py`：在 `Parent → TP` 知识图谱上计算 $\Delta\text{pAC}_{50}$ 跃升，取 Conformal 适用域内第 2 敏感轴（或第 5 百分位）作为稳健 $\text{POD}_{\text{in vitro}}$。
2. `predict_adme_opera.py`：调用开源 OPERA 命令行工具批量预测母体与全部转化产物的 $Cl_{\text{int}}$、$f_{\text{up}}$、$\log P$、$\text{p}K_a$。
3. `run_httk_ivive.R`：严格分流计算 BER（严禁对人体肝代谢物重复套用口服吸收与首过清除！）：
   - **Armitage 游离浓度校正（`armitage_eval`）**：先统一把体外名义 POD 校正为游离浓度 $C_{\text{POD, free}}$；
   - **轨道 A｜环境转化产物（经口外部摄入）**：标准口服 `httk` Monte Carlo 3-compartment / PBTK 算 $\text{AED}$ (`P5/P50/P95`)，对比实测浓度或 `母体 ExpoCast × 转化系数敏感性区间 [1%, 10%, 50%]` 算 $\text{BER} = \text{AED}_{P5} / \text{Exposure}_{P95}$；
   - **轨道 B｜人体肝代谢物（肝脏体内生成）**：用稳态质量守恒公式结合母体摄入量、吸收率、代谢转化分数 $f_m$ 与代谢物系统清除率 $Cl_{\text{total, TP}}$、游离分数 $f_{\text{up, TP}}$ 估算 $C_{\text{ss, free, TP}}$，直接计算 $\text{BER} = C_{\text{POD, free}} / C_{\text{ss, free, TP}}$；
   - 对 `is_pfas_candidate == TRUE` 启用 PFAS 专用 PBK 灵敏度分析。
4. `compute_net_risk_amplification.py`：锁定同时满足 $\Delta\text{pAC}_{50} > 1.0$ 且 $\text{BER}_{\text{TP}} < \text{BER}_{\text{parent}}$ 的全球高危“净风险跃升”清单。
