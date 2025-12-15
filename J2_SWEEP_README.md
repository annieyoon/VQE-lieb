# J2 Sweep for VQD Calculations

## 개요 (Overview)

이 스크립트는 J2 값을 0.1부터 0.9까지 변화시키면서 VQD 계산을 수행합니다.

This script performs VQD calculations while sweeping J2 from 0.1 to 0.9.

**두 가지 버전 제공:**
- **순차 버전 (Sequential)**: J2 값을 하나씩 순서대로 계산
- **병렬 버전 (Parallel)**: 모든 J2 값을 동시에 계산 (빠르지만 리소스 많이 사용)

## 파라미터 (Parameters)

- **L** = 1 (lattice size)
- **J1** = 1.0 (nearest-neighbor coupling)
- **J2** = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9] (next-nearest-neighbor coupling)
- **maxiter** = 5000 (maximum iterations)
- **seeds** = 3 (number of random seeds per level)
- **procs** = 3 (number of parallel processes)
- **states** = 2 (ground state + 1st excited state)
- **reps** = 10 (ansatz depth)

## 사용법 (Usage)

### 🐢 순차 버전 (Sequential) - 안전하고 안정적

J2 값을 하나씩 순서대로 계산합니다. 리소스 사용량이 적습니다.

```bash
# Shell 스크립트 실행
./run_j2_sweep.sh

# 또는 Python 직접 실행
python run_j2_sweep.py
```

### 🚀 병렬 버전 (Parallel) - 빠르지만 리소스 많이 사용

**모든 J2 값을 동시에 계산합니다. 9배 빠를 수 있지만 CPU/메모리를 많이 사용합니다!**

```bash
# Shell 스크립트 실행
./run_j2_sweep_parallel.sh

# 또는 Python 직접 실행
python run_j2_sweep_parallel.py
```

**⚠️ 병렬 버전 주의사항:**
- 총 27개 프로세스 동시 실행 (9 J2 × 3 procs)
- 최소 16GB RAM 권장
- CPU 코어 수가 많을수록 유리 (최소 8코어 권장)

## 결과 저장 위치 (Results Directory)

결과는 다음 위치에 저장됩니다:

**순차 버전:**
```
kmh_lieb_module/results/J2_sweep_{timestamp}/
├── J2_0.1/
│   ├── comparison.pkl
│   ├── comparison.csv
│   ├── comparison.txt
│   ├── e0_state.pkl
│   ├── e1_state.pkl
│   └── e2_state.pkl
├── J2_0.2/
│   └── ...
├── ...
├── J2_0.9/
│   └── ...
├── summary_j2_sweep.csv  # 모든 J2 값에 대한 요약
└── sweep_log.txt         # 실행 로그
```

**병렬 버전:**
```
kmh_lieb_module/results/J2_sweep_parallel_{timestamp}/
├── (동일한 구조)
```

## 출력 파일 설명 (Output Files)

### 1. 각 J2 폴더 내부 (Inside each J2 folder)

- **comparison.pkl**: 전체 결과 (pickle 형식)
- **comparison.csv**: ED vs VQD 비교 결과 (CSV 형식)
- **comparison.txt**: 사람이 읽기 쉬운 형식의 결과
- **e0_state.pkl**: Ground state (E0) 최적화 결과
- **e1_state.pkl**: 1st excited state (E1) 최적화 결과
- **e2_state.pkl**: 2nd excited state (E2) 최적화 결과

### 2. 요약 파일 (Summary files)

- **summary_j2_sweep.csv**: 모든 J2 값에 대한 에너지 요약
  - 컬럼: J2, E0_ED, E1_ED, E0_VQD, E1_VQD, Gap_ED, Gap_VQD, E0_diff, E1_diff

- **sweep_log.txt**: 전체 실행 로그
  - 각 J2 값에 대한 계산 결과
  - 성공/실패 상태
  - 에너지 값 및 차이

## 예상 실행 시간 (Estimated Runtime)

### 순차 버전 (Sequential)
- 각 J2 값당: 약 30-60분 (시스템 성능에 따라 다름)
- 전체 (9개 J2 값): 약 4.5-9시간

### 병렬 버전 (Parallel)
- 전체 (9개 J2 값 동시): 약 30-60분 (가장 느린 J2 값 기준)
- **약 9배 빠름!** (충분한 CPU 코어가 있을 경우)

## 주의사항 (Notes)

### 순차 버전
1. **장시간 실행**: 전체 sweep은 여러 시간이 걸릴 수 있습니다.
2. **중간 저장**: 각 J2 값마다 결과가 저장되므로, 중간에 중단되어도 이미 계산된 결과는 보존됩니다.
3. **리소스 사용**: 3개의 병렬 프로세스를 사용하므로 충분한 CPU 리소스가 필요합니다.

### 병렬 버전
1. **높은 리소스 사용**: 27개 프로세스가 동시에 실행됩니다!
2. **메모리 요구사항**: 최소 16GB RAM 권장 (32GB 이상 권장)
3. **CPU 요구사항**: 최소 8코어 권장 (16코어 이상 권장)
4. **시스템 부하**: 계산 중에는 다른 작업이 느려질 수 있습니다.
5. **중간 저장**: 순차 버전과 동일하게 각 J2 값마다 결과가 저장됩니다.

## 결과 분석 (Result Analysis)

### CSV 파일 읽기 (Reading CSV)

```python
import pandas as pd

# 요약 파일 읽기
df = pd.read_csv('kmh_lieb_module/results/J2_sweep_{timestamp}/summary_j2_sweep.csv')

# 에너지 플롯
import matplotlib.pyplot as plt
plt.plot(df['J2'], df['E0_ED'], 'o-', label='E0 (ED)')
plt.plot(df['J2'], df['E0_VQD'], 's-', label='E0 (VQD)')
plt.xlabel('J2')
plt.ylabel('Energy')
plt.legend()
plt.show()

# Gap 플롯
plt.plot(df['J2'], df['Gap_ED'], 'o-', label='Gap (ED)')
plt.plot(df['J2'], df['Gap_VQD'], 's-', label='Gap (VQD)')
plt.xlabel('J2')
plt.ylabel('Energy Gap (E1 - E0)')
plt.legend()
plt.show()
```

## 문제 해결 (Troubleshooting)

### 메모리 부족 (Out of Memory)

**순차 버전:**
- `PROCS` 값을 줄이세요 (예: 3 → 2 또는 1)
- 스크립트 내부의 `PROCS = 3` 라인을 수정

**병렬 버전:**
- 순차 버전을 사용하세요 (`run_j2_sweep.py`)
- 또는 J2 값을 나눠서 계산하세요 (아래 참조)

### 실행 시간이 너무 길 때 (Too Long Runtime)

**순차 버전:**
- 병렬 버전을 사용하세요 (`run_j2_sweep_parallel.py`)
- 또는 `MAXITER` 값을 줄이세요 (예: 5000 → 3000)
- 또는 `SEEDS` 값을 줄이세요 (예: 3 → 2)

**병렬 버전:**
- 이미 최대 속도입니다!

### 특정 J2 값만 계산하고 싶을 때 (Calculate specific J2 values only)

스크립트 내부의 `J2_VALUES` 리스트를 수정하세요:

```python
# 예: J2 = 0.3, 0.5, 0.7만 계산
J2_VALUES = [0.3, 0.5, 0.7]
```

### 병렬 버전에서 일부 J2만 계산하기

리소스가 부족하면 J2 값을 나눠서 계산:

```python
# 첫 번째 실행: J2 = 0.1 ~ 0.4
J2_VALUES = [0.1, 0.2, 0.3, 0.4]

# 두 번째 실행: J2 = 0.5 ~ 0.9
J2_VALUES = [0.5, 0.6, 0.7, 0.8, 0.9]
```

## 참고 (References)

- 기본 VQD 실행 스크립트: `kmh_lieb_module/run.py`
- ED 에너지 추출: `kmh_lieb_module/2-extract_ed_energies.py`
- 결과 분석 도구: `kmh_lieb_module/4-analyze-pkl-to-csv.py`

