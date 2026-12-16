# Stage 2: Transformation Product (TP) & Bioactivation Dark Matter Engine

## 待实现模块规划
1. `generate_tps.py`：调用 BioTransformer 3.0 CLI (CYP450 + 环境微生物) 与 SyGMa / CTS 规则，全库执行 1 步高概率反应，对高频暴露母体（Blood Exposome / 饮用水 Top 2,000）定向执行 2 步氧化路径（芳烃 → 酚 → 醌 / 环氧化）。
2. `collide_hrms_evidence.py`：使用 **14 位骨架连接层 `inchikey14`** 与 NORMAN SusDat、Blood Exposome、MassBank、GNPS 碰撞，输出现实世界质谱检出证据表 `tp_master_with_ms_evidence.parquet`。
