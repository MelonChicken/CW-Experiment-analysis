from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
NOTEBOOK_DIR = BASE_DIR / "notebooks"

HUMAN_DATA_PATH = DATA_DIR / "human_mock.csv"
LLM_DATA_PATH = DATA_DIR / "llm_mock.csv"

SEED = 42
N_BOOTSTRAP = 10000

MIN_EXPOSURE_RATE = 0.50
MIN_VALID_HUMAN_N = 0 # 일단 파일럿 테스트 이후 결정할거니 0으로 동작 (제한 없다는 말)

VALID_CONDITIONS = {"General", "CW"}