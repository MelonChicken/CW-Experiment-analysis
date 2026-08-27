import pandas as pd


def summarize_llm_by_rdp(df):
    """
    LLM run-level prediction 데이터를 RDP 단위로 집계한다.

    Parameters
    ----------
    df : pd.DataFrame
        task_id
        rdp_id
        condition
        run_id
        difficulty_prediction

    Returns
    -------
    pd.DataFrame
        task_id
        rdp_id
        general_mean_probability
        cw_mean_probability
        general_run_n
        cw_run_n
    """

    # RDP × condition별 평균 예측 확률과 run 수 계산
    summary = (
        df.groupby(["task_id", "rdp_id", "condition"])
        .agg(
            mean_probability=("difficulty_prediction", "mean"),
            run_n=("run_id", "nunique"),
        )
        .reset_index()
    )

    # General / CW condition을 각각 column으로 변환
    probability = (
        summary.pivot(
            index=["task_id", "rdp_id"],
            columns="condition",
            values="mean_probability",
        )
        .reset_index()
        .rename(
            columns={
                "General": "general_mean_probability",
                "CW": "cw_mean_probability",
            }
        )
    )

    run_count = (
        summary.pivot(
            index=["task_id", "rdp_id"],
            columns="condition",
            values="run_n",
        )
        .reset_index()
        .rename(
            columns={
                "General": "general_run_n",
                "CW": "cw_run_n",
            }
        )
    )

    # 두 결과 결합
    result = probability.merge(
        run_count,
        on=["task_id", "rdp_id"],
        how="left",
    )
    result.columns.name = None
    return result