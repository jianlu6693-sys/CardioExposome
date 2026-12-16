#!/usr/bin/env Rscript
# Stage 4B: Split-Route EPA HTTK 3.0.1 IVIVE Engine (Armitage Free-Concentration + Monte Carlo PBK)
#
# CRITICAL PHARMACOKINETIC DESIGN (Adjustment 1):
# - Track A (`parent` & `environmental` TPs -> ingested externally via oral route):
#     1. Apply Armitage in vitro partitioning (`armitage_eval`) to convert nominal POD (uM) -> C_POD,free (uM).
#     2. Run Monte Carlo population-variability oral reverse dosimetry (`calc_mc_oral_equiv`, model="3compartmentss")
#        to compute Administered Equivalent Dose AED (P5_conservative / P50_median / P95, mg/kg/day).
# - Track B (`human_hepatic` metabolites -> generated IN VIVO in the liver from parent):
#     * NEVER run oral `calc_mc_oral_equiv` (which double-counts gut absorption and hepatic first-pass!).
#     * Compute metabolite total systemic clearance `cl_total_Lhkg` via `calc_total_clearance()` (well-stirred
#       hepatic + renal GFR*fup) and return `pod_free_uM`, `cl_total_Lhkg`, and `fup` so downstream mass-balance
#       computes C_ss,free,TP directly against C_POD,free!

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) {
  stop("Usage: Rscript run_httk_ivive.R <input_csv> <output_csv>")
}
input_csv  <- args[1]
output_csv <- args[2]

if (!requireNamespace("httk", quietly = TRUE)) {
  stop("R package 'httk' is required. Install via: install.packages('httk')")
}
suppressPackageStartupMessages(library(httk))

df <- read.csv(input_csv, stringsAsFactors = FALSE)
cat(sprintf("[httk %s] Loaded %d unique compounds from %s\n", as.character(packageVersion("httk")), nrow(df), input_csv))

# Generate mathematically valid mod-10 checksum synthetic CAS keys for newly generated TPs
n <- nrow(df)
make_valid_cas <- function(idx) {
  body <- sprintf("999%04d%02d", idx, (idx %% 89) + 10)
  digits <- as.integer(strsplit(body, "")[[1]])
  chk <- sum(rev(digits) * seq_along(digits)) %% 10
  sprintf("%s-%s-%d", substr(body, 1, 7), substr(body, 8, 9), chk)
}
syn_cas <- vapply(seq_len(n), make_valid_cas, character(1))
syn_dtx <- sprintf("DTXSID_TP_%06d", seq_len(n))

logp_num <- as.numeric(df$logp)
# Yalkowsky General Solubility Equation (GSE) & semi-volatile organic defaults for Armitage in vitro partitioning
mp_est      <- rep(100.0, n)
logwsol_est <- pmin(1.0, pmax(-8.0, 0.5 - 0.01 * (mp_est - 25.0) - logp_num))
loghenry_est <- rep(-6.5, n)

chem_tbl <- data.frame(
  Compound     = as.character(df$inchikey14),
  CAS          = syn_cas,
  DTXSID       = syn_dtx,
  MW           = as.numeric(df$mw),
  logP         = logp_num,
  pKa_Donor    = ifelse(is.na(df$pka_donor) | !is.finite(as.numeric(df$pka_donor)), " ", as.character(round(as.numeric(df$pka_donor), 2))),
  pKa_Accept   = ifelse(is.na(df$pka_accept) | !is.finite(as.numeric(df$pka_accept)), " ", as.character(round(as.numeric(df$pka_accept), 2))),
  Human.Clint  = as.numeric(df$clint),
  Human.Funbound.plasma = as.numeric(df$fup),
  MP           = mp_est,
  logWSol      = logwsol_est,
  logHenry     = loghenry_est,
  stringsAsFactors = FALSE
)

updated_tbl <- add_chemtable(
  chem_tbl,
  current.table = chem.physical_and_invitro.data,
  data.list = list(
    Compound = "Compound",
    CAS      = "CAS",
    DTXSID   = "DTXSID",
    MW       = "MW",
    logP     = "logP",
    pKa_Donor  = "pKa_Donor",
    pKa_Accept = "pKa_Accept",
    Clint    = "Human.Clint",
    Funbound.plasma = "Human.Funbound.plasma",
    MP       = "MP",
    logWSol  = "logWSol",
    logHenry = "logHenry"
  ),
  species = "Human",
  reference = "CardioExposome_OPERA",
  overwrite = TRUE,
  suppress.messages = TRUE
)

# Register updated chemtable in .GlobalEnv AND httk namespace for httk 3.0.1 lookup compatibility
chem.physical_and_invitro.data <- updated_tbl
tryCatch({
  ns <- asNamespace("httk")
  if (bindingIsLocked("chem.physical_and_invitro.data", ns)) {
    unlockBinding("chem.physical_and_invitro.data", ns)
  }
  assign("chem.physical_and_invitro.data", updated_tbl, envir = ns)
  lockBinding("chem.physical_and_invitro.data", ns)
}, error = function(e) {})

df$pod_free_uM        <- NA_real_
df$armitage_status    <- "fallback"
df$aed_p5_mgkgday     <- NA_real_
df$aed_p50_mgkgday    <- NA_real_
df$aed_p95_mgkgday    <- NA_real_
df$cl_total_Lhkg      <- NA_real_
df$css_1mgkgday_uM    <- NA_real_
df$ivive_route        <- ifelse(df$tp_origin == "human_hepatic", "track_B_hepatic_mass_balance", "track_A_oral_httk")

eval_one <- function(i) {
  set.seed(42L + i)
  nom_uM <- as.numeric(df$robust_pod_uM[i])
  out <- list(
    pod_free_uM = NA_real_,
    armitage_status = "fallback",
    cl_total_Lhkg = NA_real_,
    aed_p5 = NA_real_,
    aed_p50 = NA_real_,
    aed_p95 = NA_real_
  )
  if (is.na(nom_uM) || nom_uM <= 0) return(out)

  # Step 1: Armitage in vitro free-concentration partitioning correction
  free_uM <- nom_uM
  tryCatch({
    arm <- suppressMessages(suppressWarnings(
      armitage_eval(
        chem.cas = syn_cas[i],
        nomconc.vector = nom_uM,
        this.well_number = 384,
        this.FBSf = 0.10
      )
    ))
    if (!is.null(arm$cfree.invitro) && is.finite(arm$cfree.invitro[1]) &&
        arm$cfree.invitro[1] >= 1e-4 * nom_uM && arm$cfree.invitro[1] <= 1.05 * nom_uM) {
      free_uM <- min(nom_uM, as.numeric(arm$cfree.invitro[1]))
      out$armitage_status <- "ok"
    } else {
      free_uM <- nom_uM * min(1.0, max(0.01, as.numeric(df$fup[i])))
    }
  }, error = function(e) {
    free_uM <<- nom_uM * min(1.0, max(0.01, as.numeric(df$fup[i])))
  })
  out$pod_free_uM <- free_uM

  # Step 2: Total systemic clearance via 3compartmentss (hepatic well-stirred + renal GFR*fup; exact params required)
  tryCatch({
    cl_val <- suppressMessages(suppressWarnings(
      calc_total_clearance(
        chem.cas = syn_cas[i],
        model = "3compartmentss",
        species = "Human",
        suppress.messages = TRUE
      )
    ))
    if (is.finite(cl_val) && cl_val > 0) {
      out$cl_total_Lhkg <- as.numeric(cl_val)
    }
  }, error = function(e) {})

  # Step 3: Track A ONLY (parent & environmental TPs) -> Monte Carlo Oral AED
  if (df$tp_origin[i] != "human_hepatic") {
    tryCatch({
      aeds <- suppressMessages(suppressWarnings(
        calc_mc_oral_equiv(
          conc = free_uM,
          chem.cas = syn_cas[i],
          species = "Human",
          which.quantile = c(0.95, 0.50, 0.05),
          model = "3compartmentss",
          samples = 200,
          output.units = "mgpkgpday",
          suppress.messages = TRUE
        )
      ))
      out$aed_p5  <- as.numeric(aeds[1])
      out$aed_p50 <- as.numeric(aeds[2])
      out$aed_p95 <- as.numeric(aeds[3])
    }, error = function(e) {})
  }
  return(out)
}

n_cores <- if (.Platform$OS.type == "unix") max(1L, min(12L, parallel::detectCores() - 2L)) else 1L
cat(sprintf("[httk] Running parallel IVIVE across %d CPU cores for %d molecules...\n", n_cores, n))
res_list <- if (n_cores > 1L) {
  parallel::mclapply(seq_len(n), eval_one, mc.cores = n_cores)
} else {
  lapply(seq_len(n), eval_one)
}

for (i in seq_len(n)) {
  r <- res_list[[i]]
  df$pod_free_uM[i]     <- r$pod_free_uM
  df$armitage_status[i] <- r$armitage_status
  df$cl_total_Lhkg[i]   <- r$cl_total_Lhkg
  df$aed_p5_mgkgday[i]  <- r$aed_p5
  df$aed_p50_mgkgday[i] <- r$aed_p50
  df$aed_p95_mgkgday[i] <- r$aed_p95
}

n_arm_ok <- sum(df$armitage_status == "ok", na.rm = TRUE)
n_cl_ok  <- sum(is.finite(df$cl_total_Lhkg), na.rm = TRUE)
n_aed_ok <- sum(is.finite(df$aed_p5_mgkgday), na.rm = TRUE)

df$pfas_sensitivity_flag <- as.logical(df$is_pfas)
write.csv(df, output_csv, row.names = FALSE)
cat(sprintf("[httk] Done! Armitage_OK=%d/%d | Cl_total_OK=%d/%d | Oral_MC_AED_OK=%d\n", n_arm_ok, n, n_cl_ok, n, n_aed_ok))
