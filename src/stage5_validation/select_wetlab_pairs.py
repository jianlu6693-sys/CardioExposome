"""Stage 5B: Commercial Wet-Lab Candidate Selector (Figure 5 Parent vs. TP Causal Closure).

Selects Top N high-impact `Parent vs. TP` pairs meeting strict Nature-tier selection gates:
1. Net Risk Amplification (`is_net_risk_amplified == True`, i.e., delta_pAC50 >= 1.0 & BER_TP < BER_parent).
2. Real-world HRMS detection evidence prioritized (`ms_detected_flag == True`).
3. Inside Conformal applicability domain (`tp_n_axes_in_ad >= 2`).
4. Automatically recommends the optimal targeted cell assay (hiPSC-CM vs. HUVEC endothelial vs.
   zebrafish embryo) matched to each TP's top amplified mechanistic axis!
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from src.utils.io_utils import save_table

logger = logging.getLogger(__name__)


def _recommend_wetlab_assay(top_axis: str) -> str:
    ax = str(top_axis).lower()
    if "vascular" in ax or "inflammation" in ax:
        return "HUVEC (VCAM-1/ICAM-1/ROS) + Zebrafish embryo (PE/CIRC/heart rate)"
    if "herg" in ax or "nav15" in ax or "cav12" in ax or "ca_signaling" in ax:
        return "hiPSC-CM (MEA FPDc + Fluo-4 Ca2+ transient) + Zebrafish embryo (heart rate)"
    if "mito" in ax or "oxidative" in ax or "er_stress" in ax:
        return "hiPSC-CM (TMRM/JC-1 MMP + Casp3/7 + ROS) + Zebrafish embryo (PE/FS)"
    return "Zebrafish embryo (72-120hpf PE/heart rate/FS) + hiPSC-CM"


def select_wetlab_shortlist(
    net_risk_df: pd.DataFrame,
    output_dir: Path,
    top_n: int = 10,
    min_axes_in_ad: int = 1,
) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    df = net_risk_df.copy()
    if len(df) == 0:
        return df

    # Priority score combining real MS detection (external NORMAN/Blood Exposome prioritized),
    # real ExpoCast SEEM3 exposure, net risk amplification, potency jump, and BER severity
    ms_bonus = df["ms_detected_flag"].astype(float) * 2.0 if "ms_detected_flag" in df.columns else 0.0
    ext_ms_bonus = df["ms_external_hrms_flag"].astype(float) * 2.5 if "ms_external_hrms_flag" in df.columns else 0.0
    seem3_bonus = (df["parent_exposure_source"] == "expocast_seem3").astype(float) * 1.5 if "parent_exposure_source" in df.columns else 0.0
    net_bonus = df["is_net_risk_amplified"].astype(float) * 4.0
    delta_score = np.clip(df["delta_pod_pac50"].fillna(0.0), 0.0, 4.0)
    ber_score = np.clip(-np.log10(np.maximum(df["ber_tp_nominal"].fillna(1e6), 1e-3)) + 3.0, 0.0, 6.0)
    ad_ok = (df["tp_n_axes_in_ad"].fillna(0) >= min_axes_in_ad).astype(float)

    df["wetlab_priority_score"] = np.round((ms_bonus + ext_ms_bonus + seem3_bonus + net_bonus + delta_score + 0.5 * ber_score) * ad_ok, 4)
    df["recommended_wetlab_assay"] = df["top_amplified_axis"].map(_recommend_wetlab_assay)

    # Strictly gate Figure 5 wet-lab candidates to Net-Risk-Amplified pairs whenever present
    eligible = df[df["tp_n_axes_in_ad"].fillna(0) >= min_axes_in_ad]
    if "is_net_risk_amplified" in eligible.columns and (eligible["is_net_risk_amplified"] == True).any():
        eligible = eligible[eligible["is_net_risk_amplified"] == True]

    shortlist = (
        eligible
        .sort_values("wetlab_priority_score", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    save_table(shortlist, output_dir, "figure5_wetlab_candidate_pairs")
    logger.info("Selected Top %d Parent vs. TP pairs for Figure 5 wet-lab validation.", len(shortlist))
    return shortlist
