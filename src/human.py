import numpy as np
import pandas as pd


def summarize_human_by_rdp(df) -> pd.DataFrame:
    """
    Participant × RDP 데이터를 RDP 단위로 집계한다.

    Returns
    -------
    DataFrame
        task_id
        rdp_id
        assigned_participant_n
        independent_exposure_n
        valid_human_n
        difficulty_n
        exposure_rate
        human_difficulty_rate
    """

    df = df.copy()

    # 독립 노출되었으며 유효한 Yes/No 응답을 제공한 경우
    df["is_valid_human"] = (
        (df["independent_exposure"] == 1)
        & (df["valid_response"] == 1)
    )

    # valid human 중 difficulty=1인 경우
    df["is_difficulty"] = (
        df["is_valid_human"]
        & (df["difficulty"] == 1)
    )

    summary = (
        df.groupby(["task_id", "rdp_id"])
        .agg(
            assigned_participant_n=("participant_id", "nunique"),
            independent_exposure_n=("independent_exposure", "sum"),
            valid_human_n=("is_valid_human", "sum"),
            difficulty_n=("is_difficulty", "sum"),
        )
        .reset_index()
    )

    # 배정된 참가자 중 실제 독립 노출된 참가자의 비율
    summary["exposure_rate"] = (
        summary["independent_exposure_n"]
        / summary["assigned_participant_n"]
    )

    # 독립 노출 + 유효 응답자 중 Difficulty=1인 비율
    summary["human_difficulty_rate"] = np.where(
        summary["valid_human_n"] > 0,
        summary["difficulty_n"] / summary["valid_human_n"],
        np.nan,
    )

    return summary
