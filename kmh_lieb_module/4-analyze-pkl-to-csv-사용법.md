# Pickle to CSV 변환 스크립트 사용 가이드

## 📊 개요

`4-analyze-pkl-to-csv.py`는 VQD 결과 pickle 파일을 읽어서 CSV 파일로 변환하는 스크립트입니다.

## 🎯 특징

- ✅ **경로를 파일 안에 직접 입력** - 매번 명령줄 인자 입력 불필요
- ✅ **자동 파일 타입 감지** - e0_state.pkl, comparison.pkl 자동 구분
- ✅ **완전한 데이터 변환** - 모든 정보를 CSV로 변환
- ✅ **에너지 히스토리 포함** - iteration별 에너지 변화 기록
- ✅ **다중 seed 결과** - 모든 seed의 결과 포함

## 🚀 사용 방법

### 1. 파일 열기

```bash
nano kmh_lieb_module/4-analyze-pkl-to-csv.py
# 또는
vim kmh_lieb_module/4-analyze-pkl-to-csv.py
```

### 2. 경로 수정

파일 상단의 `PKL_PATH` 변수를 수정합니다:

```python
# ============================================================================
# 여기에 경로를 입력하세요
# ============================================================================
PKL_PATH = "kmh_lieb_module/results/ed_vqd_L1_20251207_104916/e0_state.pkl"
# ============================================================================
```

**예시:**

```python
# E0 state 파일
PKL_PATH = "kmh_lieb_module/results/ed_vqd_L1_20251207_104916/e0_state.pkl"

# Comparison 파일
PKL_PATH = "kmh_lieb_module/results/ed_vqd_L1_20251207_104916/comparison.pkl"

# 절대 경로도 가능
PKL_PATH = "/home/annie/VQE-lieb/kmh_lieb_module/results/ed_vqd_L1_20251207_104916/e0_state.pkl"
```

### 3. 실행

```bash
python kmh_lieb_module/4-analyze-pkl-to-csv.py
```

### 4. 결과 확인

CSV 파일이 pickle 파일과 같은 디렉토리에 생성됩니다:
- 입력: `e0_state.pkl` → 출력: `e0_state.csv`
- 입력: `comparison.pkl` → 출력: `comparison.csv`

## 📋 출력 CSV 형식

### E0 State 파일 (e0_state.pkl)

```csv
=== E0 State Information ===
Parameter,Value
Lattice Size,L=1
J1,1.0
J2,0.3
Reps,5
Max Iterations,500
Num Seeds,2
Best Energy,-2.76470392
Best Seed,1001
Iterations Used,500

=== Energy History ===
Iteration,Energy
1,-1.997251
2,-1.998123
3,-1.999456
...
500,-2.76470392

=== All Seed Results ===
Seed,Energy,Iterations
1000,-2.75903413,500
1001,-2.76470392,500

=== Optimal Parameters ===
Index,Value
0,-0.0123456
1,0.0234567
...
```

### Comparison 파일 (comparison.pkl)

```csv
=== Parameters ===
Parameter,Value
lattice,L=1
J1,1.0
J2,0.3
reps,10
maxiter,5000
num_seeds,4
num_processes,4

=== Energy Comparison ===
Level,ED Energy,VQD Energy,Difference,Relative Error (%)
E0,-3.42306796,-3.42293323,0.00013473,0.0039
E1,-2.93106956,-2.93105123,0.00001833,0.0006
E2,-2.76639141,-2.76638234,0.00000907,0.0003

Pass/Fail,PASS

=== Level 0 Optimization History ===
Iteration,Energy
1,-1.996832
2,-1.997123
...

=== Level 1 Optimization History ===
Iteration,Energy,Penalty,Total Cost
1,-1.523456,50.234567,48.711111
2,-1.534567,49.876543,48.341976
...
```

## 💡 활용 예시

### Excel/Google Sheets에서 열기

1. CSV 파일을 다운로드
2. Excel 또는 Google Sheets에서 열기
3. 데이터 분석, 그래프 작성 등

### Python/Pandas로 분석

```python
import pandas as pd

# CSV 읽기
df = pd.read_csv('e0_state.csv')

# 에너지 히스토리만 추출
energy_history = df[df.iloc[:, 0] == 'Iteration'].iloc[1:]

# 플롯
import matplotlib.pyplot as plt
plt.plot(energy_history.iloc[:, 0], energy_history.iloc[:, 1])
plt.xlabel('Iteration')
plt.ylabel('Energy')
plt.show()
```

### R로 분석

```r
# CSV 읽기
data <- read.csv('e0_state.csv')

# 분석 및 시각화
# ...
```

## 🔍 지원하는 파일 타입

### 1. E0 State 파일 (`e0_state.pkl`)
- `compute_e0.sh` 또는 `--save-e0-only` 옵션으로 생성
- E0 최적화 결과만 포함
- 에너지 히스토리, 모든 seed 결과, 최적 파라미터 포함

### 2. Comparison 파일 (`comparison.pkl`)
- 전체 VQD 실행 결과 (E0, E1, E2)
- ED vs VQD 비교 결과
- 각 level별 최적화 히스토리

### 3. Generic 파일
- 위 두 가지에 해당하지 않는 pickle 파일
- 기본적인 key-value 형식으로 변환

## ⚠️ 주의사항

1. **경로 확인**: PKL_PATH가 올바른지 확인하세요
2. **파일 존재**: pickle 파일이 실제로 존재하는지 확인하세요
3. **덮어쓰기**: 같은 이름의 CSV 파일이 있으면 덮어씁니다
4. **큰 파일**: 파라미터가 많으면 CSV 파일이 클 수 있습니다

## 🛠️ 문제 해결

### 파일을 찾을 수 없음

```
❌ Error reading file: [Errno 2] No such file or directory
```

**해결**: PKL_PATH 경로를 확인하세요. 상대 경로 또는 절대 경로를 사용할 수 있습니다.

### 에너지 히스토리가 없음

구버전 `verify_ed_vs_vqd.py`로 생성된 파일은 에너지 히스토리가 없을 수 있습니다.
새로운 버전으로 다시 실행하세요.

## 📁 빠른 시작

```bash
# 1. 스크립트 열기
nano kmh_lieb_module/4-analyze-pkl-to-csv.py

# 2. PKL_PATH 수정 (14번째 줄)
PKL_PATH = "your/path/to/file.pkl"

# 3. 저장 후 실행
python kmh_lieb_module/4-analyze-pkl-to-csv.py

# 4. 결과 확인
ls -lh your/path/to/file.csv
```

완료! 🎉

