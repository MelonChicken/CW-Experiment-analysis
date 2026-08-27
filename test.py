import pandas as pd

from src.human import summarize_human_by_rdp
from src.llm import summarize_llm_by_rdp
from src.primary import (
    build_rdp_summary,
    prepare_primary_analysis,
    calculate_primary_metrics,
)
from src.bootstrap import run_bootstrap
from config import *
from src.secondary import (
    validity_weighted_mae,
    mean_signed_error,
    win_tie_loss,
    task_specific_metrics,
)
human_df = pd.read_csv("./data/raw/human_mock.csv")
llm_df = pd.read_csv("./data/raw/llm_mock.csv")


human_summary = summarize_human_by_rdp(human_df)
llm_summary = summarize_llm_by_rdp(llm_df)


rdp_summary = build_rdp_summary(
    human_summary,
    llm_summary,
)

print("=== RDP Summary ===")
print(rdp_summary)


primary_df = prepare_primary_analysis(
    rdp_summary,
    min_exposure_rate=MIN_EXPOSURE_RATE,
)

print("\n=== Primary RDP ===")
print(
    primary_df[
        [
            "task_id",
            "rdp_id",
            "exposure_rate",
            "human_difficulty_rate",
            "general_mean_probability",
            "cw_mean_probability",
            "general_error",
            "cw_error",
            "cw_advantage",
        ]
    ]
)


result = calculate_primary_metrics(primary_df)

print("\n=== Primary Result ===")
print(f"Number of RDPs : {result['n_rdp']}")
print(f"General MAE    : {result['mae_general']:.4f}")
print(f"CW MAE         : {result['mae_cw']:.4f}")
print(f"ΔMAE           : {result['delta_mae']:.4f}")

# Bootstrap진행
bootstrap_df, invalid_rate = run_bootstrap(
    human_df=human_df,
    llm_df=llm_df,
    primary_rdp_ids=primary_df["rdp_id"].tolist(),
    n_bootstrap=N_BOOTSTRAP ,
    seed=SEED
)

ci_lower = bootstrap_df[
    "delta_mae"
].quantile(0.025)

ci_upper = bootstrap_df[
    "delta_mae"
].quantile(0.975)

print("\n=== Bootstrap Result ===")

print(
    f"Observed ΔMAE : "
    f"{result['delta_mae']:.4f}"
)

print(
    f"Bootstrap Mean ΔMAE : "
    f"{bootstrap_df['delta_mae'].mean():.4f}"
)

print(
    f"95% CI : "
    f"[{ci_lower:.4f}, {ci_upper:.4f}]"
)

print(
    f"Invalid Bootstrap Rate : "
    f"{invalid_rate:.4%}"
)

# Secondary 계산
print("\n=== Secondary Analysis ===")


weighted_result = validity_weighted_mae(
    primary_df
)

print("\n[Validity-weighted MAE]")

print(
    f"General Weighted MAE : "
    f"{weighted_result['weighted_mae_general']:.4f}"
)

print(
    f"CW Weighted MAE      : "
    f"{weighted_result['weighted_mae_cw']:.4f}"
)

print(
    f"Δ Weighted MAE       : "
    f"{weighted_result['delta_weighted_mae']:.4f}"
)

bias_result = mean_signed_error(
    primary_df
)

print("\n[Mean Signed Error]")

print(
    f"General Bias : "
    f"{bias_result['bias_general']:.4f}"
)

print(
    f"CW Bias      : "
    f"{bias_result['bias_cw']:.4f}"
)

wtl_result = win_tie_loss(
    primary_df
)

print("\n[Win / Tie / Loss]")

print(
    f"CW Win      : "
    f"{wtl_result['cw_win_n']} "
    f"({wtl_result['cw_win_rate']:.1%})"
)

print(
    f"Tie         : "
    f"{wtl_result['tie_n']} "
    f"({wtl_result['tie_rate']:.1%})"
)

print(
    f"General Win : "
    f"{wtl_result['general_win_n']} "
    f"({wtl_result['general_win_rate']:.1%})"
)

task_result = task_specific_metrics(
    primary_df
)

print("\n[Task-specific Results]")
print(task_result)