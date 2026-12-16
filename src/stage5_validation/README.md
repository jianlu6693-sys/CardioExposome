# Stage 5: Dual External Validation (NHANES Cohort + Wet-Lab Shortlist)

## 待实现模块规划
1. `nhanes_validation.py`：
   - 解析美国 CDC NHANES 多周期血液/尿液污染物实测数据 + NDI 前瞻性心血管死亡随访；
   - 血清污染物按 `实测摩尔浓度 / 模型预测游离活性浓度 C_free` 算危害商；尿液代谢物主分析采用 **$\log(\text{尿肌酐})$ 协变量校正**（敏感性分析对比传统肌酐比值法）；
   - 运行复杂抽样加权前瞻性 Cox 回归（强制校正年龄、性别、种族、吸烟、BMI、SES、eGFR 及 **2 年 Lag 排除因果倒置**）；
   - **核心聚焦**：（1）WQS / g-computation 拆解各机制轴（血管内皮 vs. 线粒体 vs. 炎症等）对 CVD 死亡的主导贡献；（2）独立评估尿液代谢物负荷的前瞻性预测力（不跨基质/跨类别硬比血清母体 vs. 尿液代谢物）。
2. `select_wetlab_pairs.py`：从高 BER 净风险跃升、质谱已检出、文献未报道心脏毒性且有商业标准品的分子中，筛选 Top 5–8 对 `Parent vs. TP` 送交斑马鱼 / hiPSC-CM / HUVEC 湿实验因果闭环验证。
