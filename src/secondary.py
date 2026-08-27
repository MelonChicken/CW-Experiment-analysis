# src/secondary.py

import numpy as np
import pandas as pd


def validity_weighted_mae(primary_df):
    """
    valid_human_n을 가중치로 사용하여
    General / CW의 weighted MAE를 계산한다.

    Returns
    -------
    dict
        weighted_mae_general
        weighted_mae_cw
        delta_weighted_mae
    """

    weights = primary_df["valid_human_n"]

    weighted_mae_general = np.average(
        primary_df["general_error"],
        weights=weights,
    )

    weighted_mae_cw = np.average(
        primary_df["cw_error"],
        weights=weights,
    )

    delta_weighted_mae = (
        weighted_mae_general
        - weighted_mae_cw
    )

    return {
        "weighted_mae_general": weighted_mae_general,
        "weighted_mae_cw": weighted_mae_cw,
        "delta_weighted_mae": delta_weighted_mae,
    }


def mean_signed_error(primary_df):
    """
    Human Difficulty Rate 대비 LLM의 평균 signed error를 계산한다.

    양수: Difficulty 과대예측
    음수: Difficulty 과소예측

    Returns
    -------
    dict
        bias_general
        bias_cw
    """

    general_signed_error = (
        primary_df["general_mean_probability"]
        - primary_df["human_difficulty_rate"]
    )

    cw_signed_error = (
        primary_df["cw_mean_probability"]
        - primary_df["human_difficulty_rate"]
    )

    return {
        "bias_general": general_signed_error.mean(),
        "bias_cw": cw_signed_error.mean(),
    }


def win_tie_loss(primary_df, tolerance=1e-12):
    """
    각 RDP에서 General과 CW의 Absolute Error를 비교한다.

    CW error < General error   → CW Win
    두 error가 동일           → Tie
    CW error > General error   → General Win

    Parameters
    ----------
    tolerance : float
        floating-point 오차를 고려한 tie 기준

    Returns
    -------
    dict
    """

    diff = (
        primary_df["general_error"]
        - primary_df["cw_error"]
    )

    cw_win = (diff > tolerance).sum()
    general_win = (diff < -tolerance).sum()
    tie = (diff.abs() <= tolerance).sum()

    n = len(primary_df)

    return {
        "n_rdp": n,

        "cw_win_n": cw_win,
        "tie_n": tie,
        "general_win_n": general_win,

        "cw_win_rate": cw_win / n,
        "tie_rate": tie / n,
        "general_win_rate": general_win / n,
    }


def task_specific_metrics(primary_df):
    """
    Task별 General MAE, CW MAE, ΔMAE를 계산한다.

    Returns
    -------
    pd.DataFrame
        task_id
        n_rdp
        mae_general
        mae_cw
        delta_mae
    """

    results = []

    for task_id, group in primary_df.groupby("task_id"):

        mae_general = group["general_error"].mean()
        mae_cw = group["cw_error"].mean()

        results.append(
            {
                "task_id": task_id,
                "n_rdp": len(group),
                "mae_general": mae_general,
                "mae_cw": mae_cw,
                "delta_mae": mae_general - mae_cw,
            }
        )

    return pd.DataFrame(results)