# Stage 3: Decoupled Multi-Task (Classification + Regression) & Conformal Uncertainty

## 待实现模块规划
1. `train_baseline.py`：Morgan 指纹 + RDKit 理化描述符 → LightGBM / XGBoost（分类 AUROC/PR-AUC + 回归 RMSE/$R^2$），同时在 `split_scaffold` 与 `split_drug_to_env_ood` 上建立严谨基线。
2. `train_multitask_gnn.py`：在云端 RTX 4090 上训练 Chemprop v2 / Uni-Mol 解耦多任务架构（电生理分支 vs. 线粒体/细胞机制分支 vs. 斑马鱼/临床分支），显式检验并缓解 Drug→Env 负迁移。
3. `conformal_calibration.py`：Deep Ensemble + MAPIE Conformal Prediction，为全库转化产物盲筛提供严格 OOD 置信区间与适用域过滤。
