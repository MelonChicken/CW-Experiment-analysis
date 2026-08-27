# CW Statistical Analysis

Cognitive Walkthrough(CW) 기반 LLM 사용성 평가 실험의 통계 분석을 위한 Python 프로젝트입니다.

Human usability test에서 수집한 RDP(Reference Decision Point)별 사용자 Difficulty와 General / CW-based LLM의 Difficulty Prediction을 비교하여 다음 지표를 계산합니다.

* Human Difficulty Rate
* General / CW Mean Prediction Probability
* RDP별 Absolute Error
* General / CW MAE
* ΔMAE (`General MAE - CW MAE`)
* Participant + LLM Run Bootstrap 95% CI
* Validity-weighted MAE
* Mean Signed Error
* RDP Win / Tie / Loss
* Task별 MAE / ΔMAE

현재는 분석 파이프라인 검증을 위해 Mock CSV 데이터를 사용합니다.

## Project Structure

```text
cw_analysis/
│
├─ data/
│  └─ raw/
│     ├─ human_mock.csv
│     └─ llm_mock.csv
│
├─ notebooks/
│  └─ CW_Statistical_Analysis.ipynb
│
├─ results/
│  ├─ rdp_summary.csv
│  ├─ primary_rdp_results.csv
│  ├─ bootstrap_results.csv
│  ├─ task_specific_results.csv
│  └─ figures/
│     └─ bootstrap_delta_mae.png
│
├─ src/
│  ├─ human.py
│  ├─ llm.py
│  ├─ primary.py
│  ├─ bootstrap.py
│  ├─ secondary.py
│  ├─ utils.py
│  └─ validation.py
│
├─ config.py
├─ test.py
├─ requirements.txt
└─ README.md
```

### 주요 파일

* `human.py`
  Participant × RDP 데이터를 집계하여 RDP별 Human Difficulty Rate를 계산합니다.

* `llm.py`
  General / CW 조건의 반복 실행 결과를 RDP별 Mean Prediction Probability로 집계합니다.

* `primary.py`
  Human과 LLM 결과를 결합하고 Primary RDP를 선택하여 Absolute Error, MAE, ΔMAE를 계산합니다.

* `bootstrap.py`
  Participant와 LLM Run을 복원추출하여 ΔMAE의 Bootstrap 분포와 95% Confidence Interval을 계산하고 시각화합니다.

* `secondary.py`
  Validity-weighted MAE, Mean Signed Error, Win / Tie / Loss, Task별 결과를 계산합니다.

* `utils.py`
  분석 결과 CSV 및 Figure 저장 등의 공통 I/O 기능을 담당합니다.

* `validation.py`
  실제 데이터 적용 시 입력 데이터의 구조와 값의 정합성을 검증하기 위한 모듈입니다.

* `config.py`
  데이터 경로, Bootstrap 반복 횟수, random seed, Primary RDP exposure threshold 등의 설정을 관리합니다.

## Analysis Pipeline

```text
Human Raw Data
      ↓
Human Difficulty Rate
      │
      ├────────────────┐
      │                │
LLM Run Data           │
      ↓                │
Mean Prediction        │
      └───────┬────────┘
              ↓
         RDP Summary
              ↓
     Primary RDP Selection
              ↓
       Absolute Error
              ↓
     General / CW MAE
              ↓
           ΔMAE
              ↓
Participant + LLM Run Bootstrap
              ↓
        Bootstrap 95% CI
              ↓
       Secondary Analysis
```

ΔMAE는 다음과 같이 정의합니다.

```text
ΔMAE = General MAE - CW MAE
```

따라서:

* `ΔMAE > 0`: CW-based LLM의 예측 오차가 더 작음
* `ΔMAE = 0`: 두 조건의 차이가 없음
* `ΔMAE < 0`: General LLM의 예측 오차가 더 작음

## Installation

Python 가상환경을 생성한 뒤 필요한 패키지를 설치합니다.

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

패키지 설치:

```bash
pip install -r requirements.txt
```

## Run

### Jupyter Notebook

프로젝트 루트에서 Jupyter를 실행합니다.

```bash
jupyter notebook
```

이후 다음 Notebook을 실행합니다.

```text
notebooks/CW_Statistical_Analysis.ipynb
```

Notebook의 모든 Cell을 순서대로 실행하면 Human/LLM 집계부터 Bootstrap 및 Secondary Analysis까지 전체 분석을 수행할 수 있습니다.

### Test Pipeline

전체 분석 파이프라인의 동작을 빠르게 확인하려면 프로젝트 루트에서 다음을 실행합니다.

```bash
python test.py
```

Mock data 기준으로 다음 결과가 출력됩니다.

```text
RDP Summary
Primary RDP
Primary Result
Bootstrap Result
Secondary Analysis
```

## Input Data

### Human

`data/raw/human_mock.csv`

주요 필드:

```text
participant_id
task_id
rdp_id
independent_exposure
response
valid_response
difficulty
```

### LLM

`data/raw/llm_mock.csv`

주요 필드:

```text
task_id
rdp_id
condition
run_id
difficulty_prediction
```

`difficulty_prediction`은 `0~1` 범위의 RDP별 사용자 Difficulty 예측 확률입니다.

현재 Mock data는 20명의 Human participant와 각 RDP별 General / CW 조건 10회 실행 결과로 구성되어 있습니다.
