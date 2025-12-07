# Energy vs Step 플롯 사용 가이드

## 📊 개요

`analyze_plot_energy_vs_step.py`는 VQD (Variational Quantum Deflation) 최적화 과정에서 에너지가 iteration step에 따라 어떻게 변하는지 시각화하는 스크립트입니다.

## 🔧 기능

- ✅ VQD 최적화 과정의 에너지 변화 추적
- ✅ 참값(ED 결과) 점선으로 표시
- ✅ 여러 random seed 결과 동시 표시
- ✅ 최적 seed 강조 표시
- ✅ 고해상도 PNG 이미지 자동 저장

## 📝 사용법

### 기본 사용

```bash
python kmh_lieb_module/analyze_plot_energy_vs_step.py <pkl_file>
```

### 참값과 함께 플롯

```bash
python kmh_lieb_module/analyze_plot_energy_vs_step.py <pkl_file> <reference_energy>
```

### 출력 파일 지정

```bash
python kmh_lieb_module/analyze_plot_energy_vs_step.py <pkl_file> <reference_energy> <output_file>
```

## 💡 예시

### 1. E0 (Ground State) 플롯

```bash
# 기본 플롯
python kmh_lieb_module/analyze_plot_energy_vs_step.py \
    kmh_lieb_module/results/ed_vqd_L1_20251207_104916/e0_state.pkl

# 참값 없이 플롯 (E0의 경우 참값은 보통 필요 없음)
python kmh_lieb_module/analyze_plot_energy_vs_step.py \
    kmh_lieb_module/results/ed_vqd_L1_20251207_104916/e0_state.pkl \
    -3.423068
```

### 2. E1 (1st Excited State) 플롯 - 참값 포함

```bash
# E1의 참값은 -2.931070
python kmh_lieb_module/analyze_plot_energy_vs_step.py \
    kmh_lieb_module/results/ed_vqd_L1_20251207_104916/comparison.pkl \
    -2.931070
```

실행하면 어떤 level을 플롯할지 물어봅니다:
```
Available energy levels: 0 to 2
Which level to plot? (0=ground, 1=1st excited, 2=2nd excited): 1
```

### 3. 출력 파일 이름 지정

```bash
python kmh_lieb_module/analyze_plot_energy_vs_step.py \
    kmh_lieb_module/results/ed_vqd_L1_20251207_104916/e0_state.pkl \
    -2.931070 \
    my_custom_plot.png
```

## 📂 입력 파일 형식

스크립트는 두 가지 형식의 pickle 파일을 지원합니다:

### 1. `e0_state.pkl` (E0만 저장)
- `compute_e0.sh` 또는 `--save-e0-only` 옵션으로 생성
- E0 최적화 결과만 포함
- 자동으로 E0 플롯 생성

### 2. `comparison.pkl` (전체 비교 결과)
- 전체 VQD 실행 결과 (E0, E1, E2)
- 실행 시 어떤 level을 플롯할지 선택 가능

## 📈 플롯 내용

생성되는 플롯에는 다음이 포함됩니다:

1. **VQD Energy 곡선** (파란색 실선)
   - 최적화 과정에서의 에너지 변화

2. **Reference Energy** (빨간색 점선)
   - ED (Exact Diagonalization) 참값
   - 명령줄에서 지정한 경우에만 표시

3. **Final VQD Energy** (초록색 점선)
   - 최종 수렴 에너지

4. **Multiple Seed Results** (여러 색상)
   - 각 random seed의 최적화 경로
   - 최적 seed는 굵은 선으로 강조
   - 다른 seed는 얇고 투명하게 표시

## 🎯 참값 (Reference Energy)

L=1 격자, J1=1.0, J2=0.3 기준:

- **E0 (Ground State)**: -3.423068
- **E1 (1st Excited)**: -2.931070
- **E2 (2nd Excited)**: -2.766391

## 🔍 출력 예시

```
======================================================================
Plotting Energy vs Step
File: kmh_lieb_module/results/ed_vqd_L1_20251207_104916/e0_state.pkl
======================================================================

📊 Data Info:
   Lattice: L=1
   J1=1.0, J2=0.3, reps=5
   Energy level: 0
   Best energy: -2.76470392
   History length: 500 steps

   Plotting 2 seed results...

✅ Plot saved to: kmh_lieb_module/results/ed_vqd_L1_20251207_104916/e0_state_energy_plot.png

======================================================================
```

## ⚠️ 주의사항

1. **에너지 히스토리 필요**: 이 스크립트는 수정된 `verify_ed_vs_vqd.py`로 생성된 파일만 지원합니다.
   - 기존 파일에는 에너지 히스토리가 없어 플롯할 수 없습니다.
   - 새로운 VQD 실행이 필요합니다.

2. **자동 출력 경로**: 출력 파일을 지정하지 않으면 입력 파일과 같은 디렉토리에 `<filename>_energy_plot.png`로 저장됩니다.

3. **GUI 필요**: `matplotlib`가 GUI를 사용하므로 X11 forwarding이나 디스플레이가 필요합니다.
   - 서버에서 실행 시 `show_plot=False` 옵션 사용 권장

## 🚀 빠른 시작

```bash
# 1. 새로운 VQD 실행 (에너지 히스토리 포함)
python kmh_lieb_module/verify_ed_vs_vqd.py L=1 1.0 0.3 5 500 2 2 --save-e0-only

# 2. 생성된 파일로 플롯
python kmh_lieb_module/analyze_plot_energy_vs_step.py \
    kmh_lieb_module/results/ed_vqd_L1_<timestamp>/e0_state.pkl \
    -2.931070
```

완료! 🎉

