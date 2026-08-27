from pathlib import Path
import pandas as pd


def ensure_directory(path):
    """
    디렉터리가 없으면 생성한다.
    """

    path = Path(path)
    path.mkdir(
        parents=True,
        exist_ok=True,
    )

    return path

def save_dataframe(
    df,
    filename,
    output_dir="./results",
    index=False,
):
    """
    DataFrame을 CSV로 저장한다.

    Parameters
    ----------
    df : pd.DataFrame

    filename : str
        예: 'rdp_summary.csv'

    output_dir : str or Path
        결과 저장 디렉터리

    index : bool
        pandas index 저장 여부

    Returns
    -------
    Path
        저장된 파일 경로
    """

    output_dir = ensure_directory(
        output_dir
    )

    output_path = (
        output_dir / filename
    )

    df.to_csv(
        output_path,
        index=index,
        encoding="utf-8-sig",
    )

    return output_path

def save_analysis_results(
    rdp_summary,
    primary_df,
    bootstrap_df,
    task_result,
    output_dir="./results",
):
    """
    H1 통계 분석의 주요 DataFrame 결과를 CSV로 저장한다.
    """

    output_dir = ensure_directory(
        output_dir
    )

    paths = {}

    paths["rdp_summary"] = save_dataframe(
        rdp_summary,
        "rdp_summary.csv",
        output_dir,
    )

    paths["primary"] = save_dataframe(
        primary_df,
        "primary_rdp_results.csv",
        output_dir,
    )

    paths["bootstrap"] = save_dataframe(
        bootstrap_df,
        "bootstrap_results.csv",
        output_dir,
    )

    paths["task"] = save_dataframe(
        task_result,
        "task_specific_results.csv",
        output_dir,
    )

    return paths

def save_figure(
    fig,
    filename,
    output_dir="./results/figures",
    dpi=300,
):
    """
    matplotlib Figure를 저장한다.
    """

    output_dir = ensure_directory(
        output_dir
    )

    output_path = (
        output_dir / filename
    )

    fig.savefig(
        output_path,
        dpi=dpi,
        bbox_inches="tight",
    )

    return output_path