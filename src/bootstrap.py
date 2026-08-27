# src/bootstrap.py

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.human import summarize_human_by_rdp
from src.llm import summarize_llm_by_rdp
from src.primary import (
    build_rdp_summary,
    prepare_primary_analysis,
    calculate_primary_metrics,
)


def resample_participants(df, rng):
    """
    participant_id 단위로 복원추출한다.

    한 참가자가 선택되면 해당 참가자의 모든 Task/RDP row를 함께 가져온다.
    """

    participant_ids = df["participant_id"].unique()

    sampled_ids = rng.choice(
        participant_ids,
        size=len(participant_ids),
        replace=True,
    )

    sampled_dfs = []

    for bootstrap_id, participant_id in enumerate(sampled_ids):
        participant_df = df[
            df["participant_id"] == participant_id
            ].copy()

        # 같은 participant가 여러 번 뽑힐 수 있으므로
        # bootstrap 내부에서는 새로운 participant ID를 부여
        participant_df["participant_id"] = (
            f"BOOT_{bootstrap_id:03d}"
        )

        sampled_dfs.append(participant_df)

    return pd.concat(
        sampled_dfs,
        ignore_index=True,
    )


def resample_llm_runs(df, rng):
    """
    각 task_id × rdp_id × condition 내부에서
    LLM run을 복원추출한다.
    """

    sampled_groups = []

    group_cols = [
        "task_id",
        "rdp_id",
        "condition",
    ]

    for _, group in df.groupby(group_cols):
        sampled_indices = rng.choice(
            group.index,
            size=len(group),
            replace=True,
        )

        sampled_group = group.loc[
            sampled_indices
        ].copy()

        # bootstrap 내부 run ID 재부여
        sampled_group["run_id"] = [
            f"BOOT_RUN_{i:03d}"
            for i in range(len(sampled_group))
        ]

        sampled_groups.append(sampled_group)

    return pd.concat(
        sampled_groups,
        ignore_index=True,
    )

def run_bootstrap(
        human_df,
        llm_df,
        primary_rdp_ids,
        n_bootstrap=10000,
        seed=42,
):
    """
    Participant + LLM Run 기반 bootstrap으로
    ΔMAE 분포를 생성한다.
    """

    rng = np.random.default_rng(seed)

    results = []

    valid_count = 0
    invalid_count = 0

    primary_rdp_ids = set(primary_rdp_ids)

    while valid_count < n_bootstrap:

        # --------------------------------
        # 1. Human participant resampling
        # --------------------------------

        human_boot = resample_participants(
            human_df,
            rng,
        )

        human_summary = summarize_human_by_rdp(
            human_boot
        )

        # Primary RDP만 확인
        human_primary = human_summary[
            human_summary["rdp_id"].isin(
                primary_rdp_ids
            )
        ]

        # 어떤 Primary RDP라도 valid_human_n == 0이면
        # 해당 replicate 폐기
        if (
                human_primary["valid_human_n"] == 0
        ).any():
            invalid_count += 1
            continue

        # --------------------------------
        # 2. LLM run resampling
        # --------------------------------

        llm_boot = resample_llm_runs(
            llm_df,
            rng,
        )

        llm_summary = summarize_llm_by_rdp(
            llm_boot
        )

        # --------------------------------
        # 3. Human + LLM 결합
        # --------------------------------

        rdp_summary = build_rdp_summary(
            human_summary,
            llm_summary,
        )

        # 원 데이터에서 정해진 Primary RDP만 사용
        primary_df = rdp_summary[
            rdp_summary["rdp_id"].isin(
                primary_rdp_ids
            )
        ].copy()

        # 여기서는 exposure filter를 다시 적용하지 않음 (이미 primary_df를 만드는 과정에서 진행한 부분)
        primary_df["general_error"] = (
                primary_df["general_mean_probability"]
                - primary_df["human_difficulty_rate"]
        ).abs()

        primary_df["cw_error"] = (
                primary_df["cw_mean_probability"]
                - primary_df["human_difficulty_rate"]
        ).abs()

        primary_df["cw_advantage"] = (
                primary_df["general_error"]
                - primary_df["cw_error"]
        )

        # --------------------------------
        # 4. MAE / ΔMAE
        # --------------------------------

        metrics = calculate_primary_metrics(
            primary_df
        )

        results.append(
            {
                "bootstrap_id": valid_count,
                "mae_general": metrics[
                    "mae_general"
                ],
                "mae_cw": metrics[
                    "mae_cw"
                ],
                "delta_mae": metrics[
                    "delta_mae"
                ],
            }
        )

        valid_count += 1

    bootstrap_df = pd.DataFrame(results)

    invalid_rate = (
            invalid_count
            / (valid_count + invalid_count)
    )

    return bootstrap_df, invalid_rate

def plot_bootstrap_distribution(
    bootstrap_df,
    observed_delta=None,
    ci_lower=None,
    ci_upper=None,
    bins=40,
):
    """
    Bootstrap ΔMAE 분포를 시각화한다.

    Parameters
    ----------
    bootstrap_df : pd.DataFrame
        run_bootstrap()의 결과.
        'delta_mae' column이 필요하다.

    observed_delta : float, optional
        원 데이터에서 관측된 ΔMAE.
        제공되면 vertical line으로 표시한다.

    ci_lower : float, optional
        Bootstrap 95% CI lower bound.

    ci_upper : float, optional
        Bootstrap 95% CI upper bound.

    bins : int
        Histogram bin 개수.

    Returns
    -------
    fig, ax
        matplotlib Figure와 Axes 객체
    """

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(
        bootstrap_df["delta_mae"],
        bins=bins,
        alpha=0.8,
    )

    # ΔMAE = 0 기준선
    ax.axvline(
        0,
        linestyle="--",
        label="ΔMAE = 0",
    )

    # 실제 관측 ΔMAE
    if observed_delta is not None:
        ax.axvline(
            observed_delta,
            linestyle="-",
            label=f"Observed ΔMAE = {observed_delta:.4f}",
        )

    # Bootstrap CI
    if ci_lower is not None:
        ax.axvline(
            ci_lower,
            linestyle=":",
            label=f"95% CI Lower = {ci_lower:.4f}",
        )

    if ci_upper is not None:
        ax.axvline(
            ci_upper,
            linestyle=":",
            label=f"95% CI Upper = {ci_upper:.4f}",
        )

    ax.set_title("Bootstrap Distribution of ΔMAE")
    ax.set_xlabel("ΔMAE (General MAE - CW MAE)")
    ax.set_ylabel("Frequency")

    ax.legend()

    fig.tight_layout()

    return fig, ax

def calculate_bootstrap_ci(
    bootstrap_df,
    column="delta_mae",
    confidence=0.95,
):
    """
    Percentile bootstrap confidence interval을 계산한다.
    """

    alpha = 1 - confidence

    lower = bootstrap_df[column].quantile(
        alpha / 2
    )

    upper = bootstrap_df[column].quantile(
        1 - alpha / 2
    )

    return lower, upper