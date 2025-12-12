# Spin Correlation Heatmap Plotter 사용법

## 개요
`5-plot_spin_correlation.py`는 VQD 최적화로 얻은 상태 파일(`.pkl`)을 읽어서 spin-spin correlation matrix를 계산하고 heatmap으로 시각화하는 스크립트입니다.

## 기능
- `.pkl` 파일에서 최적화된 파라미터를 읽어 statevector 재구성
- 모든 큐빗 쌍에 대한 spin correlation 계산: `⟨S⃗ᵢ · S⃗ⱼ⟩ = (1/4) × (⟨XᵢXⱼ⟩ + ⟨YᵢYⱼ⟩ + ⟨ZᵢZⱼ⟩)`
- Heatmap 시각화 및 저장

## 사용법

스크립트 내부의 `pkl_path` 변수를 수정하여 분석할 파일을 지정합니다:

```python
# 예시
pkl_path = "results/ed_vqd_L1_J2=0.3_s=0/e0_state.pkl"
pkl_path = "results/ed_vqd_L1_J2=0.3_s=0/e1_state.pkl"
pkl_path = "results/ed_vqd_L1_J2=0.7_s=0/e0_state.pkl"
```

그 후 실행:
```bash
python 5-plot_spin_correlation.py
```

## 출력
- **출력 파일**: `<input_filename>_spin_correlation.png`
- **저장 위치**: 입력 `.pkl` 파일과 동일한 디렉토리

예시:
- 입력: `results/ed_vqd_L1_J2=0.3_s=0/e0_state.pkl`
- 출력: `results/ed_vqd_L1_J2=0.3_s=0/e0_state_spin_correlation.png`

## Heatmap 해석

### 표시 요소
- **○ (검은 실선 원)**: Nearest Neighbor (NN) 쌍
  - Lieb lattice의 NN edges에 해당하는 큐빗 쌍을 표시
  - J1 coupling이 작용하는 쌍

- **○ (회색 점선 원)**: Next-Nearest Neighbor (NNN) 쌍
  - Lieb lattice의 NNN edges에 해당하는 큐빗 쌍을 표시
  - J2 coupling이 작용하는 쌍

- 모든 edge 정보는 `kmh_j1j2_lieb_minimal.py`의 lattice 정의에서 자동으로 가져옴

### 색상 스케일
- **빨강**: 양의 correlation (평행한 스핀)
- **파랑**: 음의 correlation (반평행한 스핀)
- **흰색**: 상관관계 없음

### 값의 범위
- **대각선 요소**: 0.75 (spin-1/2의 자기 상관 `⟨S⃗ᵢ · S⃗ᵢ⟩ = 3/4`)
- **비대각선 요소**: -0.75 ~ 0.75
  - -0.75: 완전한 singlet 상태 (반평행)
  - 0: 상관관계 없음
  - 0.75: 완전한 triplet 상태 (평행)

### VBS 상태의 특징
VBS (Valence Bond Solid) 상태에서는:
- **Paired qubits**: 강한 음의 correlation (-0.75에 가까움)
- **Non-paired qubits**: 약한 correlation (0에 가까움)

## 의존성
스크립트는 다음 모듈들을 사용합니다:
- `kmh_j1j2_lieb_minimal.py`: Lattice 구성, Hamiltonian, Ansatz 빌드
- `1-run.py`: Lattice configuration 함수 (mixer_layers, pairs)

## 필요한 패키지
- qiskit
- numpy
- matplotlib
- seaborn
- pickle (Python 표준 라이브러리)

## 주의사항
1. `.pkl` 파일은 반드시 다음 정보를 포함해야 합니다:
   - `params`: 최적화된 파라미터
   - `lattice_size`: 'L=1', 'L=2', 또는 'L=4'
   - `J1`, `J2`: 커플링 상수
   - `reps`: Ansatz 반복 횟수
   - `level`: 에너지 레벨 (0, 1, 2, ...)
   - `energy`: 에너지 값

2. 계산 시간은 큐빗 수의 제곱에 비례합니다:
   - L=1 (8 qubits): ~수 초
   - L=2 (13 qubits): ~수십 초
   - L=4 (21 qubits): ~수 분

## 예시 출력
```
======================================================================
Spin Correlation Heatmap Plotter
======================================================================
Loading state from: results/ed_vqd_L1_J2=0.3_s=0/e0_state.pkl
Lattice: L=1, J1=1.0, J2=0.3, reps=10
Energy level: E0 = -3.42306641
Number of parameters: 129

Reconstructing statevector...
L=1 Custom Pairing: [(0, 1), (2, 4), (3, 5), (6, 7)]
Number of qubits: 8
Computing spin correlation matrix...
Plotting heatmap...
✅ Heatmap saved to: results/ed_vqd_L1_J2=0.3_s=0/e0_state_spin_correlation.png

======================================================================
✅ Done!
======================================================================
```

