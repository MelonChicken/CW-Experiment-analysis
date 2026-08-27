# src/primary.py

import pandas as pd


def build_rdp_summary(human_summary, llm_summary):
    """
    Human RDP summary와 LLM RDP summary를 결합한다.

    Parameters
    ----------
    human_summary : pd.DataFrame
        summarize_human_by_rdp()의 결과

    llm_summary : pd.DataFrame
        summarize_llm_by_rdp()의 결과

    Returns
    -------
    pd.DataFrame
        task_id
        rdp_id
        assigned_participant_n
        independent_exposure_n
        valid_human_n
        difficulty_n
        exposure_rate
        human_difficulty_rate
        cw_mean_probability
        general_mean_probability
        cw_run_n
        general_run_n
    """

    result = human_summary.merge(
        llm_summary,
        on=["task_id", "rdp_id"],
        how="inner",
    )

    return result


def prepare_primary_analysis(
    rdp_summary,
    min_exposure_rate=0.50,
):
    """
    Primary Analysis에 포함할 RDP를 선택하고
    RDP별 General/CW Absolute Error와 CW Advantage를 계산한다.

    Parameters
    ----------
    rdp_summary : pd.DataFrame
        build_rdp_summary()의 결과

    min_exposure_rate : float
        Primary Analysis에 포함할 최소 exposure rate

    Returns
    -------
    pd.DataFrame
        Primary Analysis에 포함된 RDP와 RDP별 error
    """

    primary = rdp_summary[
        rdp_summary["exposure_rate"] >= min_exposure_rate
    ].copy()

    # General LLM Absolute Error
    primary["general_error"] = (
        primary["general_mean_probability"]
        - primary["human_difficulty_rate"]
    ).abs()

    # CW-based LLM Absolute Error
    primary["cw_error"] = (
        primary["cw_mean_probability"]
        - primary["human_difficulty_rate"]
    ).abs()

    # 양수일수록 CW가 General보다 Human에 가까움
    primary["cw_advantage"] = (
        primary["general_error"]
        - primary["cw_error"]
    )

    return primary


def calculate_primary_metrics(primary_df):
    """
    General MAE, CW MAE, ΔMAE를 계산한다.

    ΔMAE = MAE_General - MAE_CW

    ΔMAE > 0 : CW 우위
    ΔMAE = 0 : 차이 없음
    ΔMAE < 0 : General 우위

    Parameters
    ----------
    primary_df : pd.DataFrame
        prepare_primary_analysis()의 결과

    Returns
    -------
    dict
        n_rdp
        mae_general
        mae_cw
        delta_mae
    """

    mae_general = primary_df["general_error"].mean()
    mae_cw = primary_df["cw_error"].mean()

    delta_mae = mae_general - mae_cw

    return {
        "n_rdp": len(primary_df),
        "mae_general": mae_general,
        "mae_cw": mae_cw,
        "delta_mae": delta_mae,
    }