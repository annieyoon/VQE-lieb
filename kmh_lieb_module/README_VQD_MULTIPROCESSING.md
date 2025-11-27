# VQD Multi-seed Parallel Optimization

ED (Exact Diagonalization)와 VQD (Variational Quantum Deflation) 결과를 비교하는 스크립트입니다.
각 energy level에서 여러 initial seed를 병렬로 실행하여 가장 낮은 에너지를 선택합니다.

## 주요 기능

- **멀티프로세싱**: 각 level에서 여러 seed를 병렬로 실행하여 시간 절약
- **Multi-seed 최적화**: 여러 초기값을 시도하여 더 좋은 local minimum 발견
- **Level-by-level 최적화**: 이전 level의 최적 결과를 다음 level의 초기값으로 사용
- **자동 결과 저장**: PKL, CSV, TXT 형식으로 결과 자동 저장

## 알고리즘 동작 방식

### 1. Level-by-level 최적화
```
Level 0 (Ground State):
  - seed 1000, 1001, 1002, 1003을 병렬로 실행
  - 가장 낮은 에너지를 가진 결과 선택 → E0, params0

Level 1 (1st Excited State):
  - seed 2000, 2001, 2002, 2003을 병렬로 실행
  - 모든 실행에서 params0를 초기값으로 사용
  - Level 0의 상태와 orthogonal하도록 deflation 적용
  - 가장 낮은 에너지를 가진 결과 선택 → E1, params1

Level 2 (2nd Excited State):
  - seed 3000, 3001, 3002, 3003을 병렬로 실행
  - 모든 실행에서 params1을 초기값으로 사용
  - Level 0, 1의 상태들과 orthogonal하도록 deflation 적용
  - 가장 낮은 에너지를 가진 결과 선택 → E2, params2
```

### 2. Deflation 메커니즘
각 excited state 최적화 시, 이전 level의 상태들과의 overlap을 penalty로 추가:
```
Cost = Energy + β × Σ(overlap with previous states)
```
- β = 50.0 (deflation strength)

## 사용 방법

### 기본 사용법

```bash
python verify_ed_vs_vqd.py [lattice_size] [J1] [J2] [reps] [maxiter] [num_seeds] [num_processes]
```

### 파라미터 설명

| 파라미터 | 설명 | 기본값 |
|---------|------|--------|
| `lattice_size` | Lattice 크기 ('L=1', 'L=2', 'L=4') | 'L=1' |
| `J1` | Nearest-neighbor coupling | 1.0 |
| `J2` | Next-nearest-neighbor coupling | 0.3 |
| `reps` | VQD ansatz depth (p-layers) | 10 |
| `maxiter` | 최적화 최대 반복 횟수 | 5000 |
| `num_seeds` | 각 level에서 시도할 seed 개수 | 4 |
| `num_processes` | 병렬 프로세스 개수 | CPU 코어 수 |

### 사용 예시

#### 1. L=1 lattice, 기본 설정
```bash
python verify_ed_vs_vqd.py L=1
```

#### 2. L=1 lattice, 4개 seed, 4개 프로세스
```bash
python verify_ed_vs_vqd.py L=1 1.0 0.3 10 5000 4 4
```

#### 3. L=2 lattice, 8개 seed, 8개 프로세스 (더 정확한 결과)
```bash
python verify_ed_vs_vqd.py L=2 1.0 0.3 10 5000 8 8
```

#### 4. L=4 lattice, 높은 정확도 설정
```bash
python verify_ed_vs_vqd.py L=4 1.0 0.3 15 10000 8 8
```

#### 5. 디버깅용 (순차 실행)
```bash
python verify_ed_vs_vqd.py L=1 1.0 0.3 2 100 2 1
```

## Python API 사용

### 함수 호출 방식

```python
from verify_ed_vs_vqd import compare_ed_vqd

# 기본 사용
results, save_paths = compare_ed_vqd(
    lattice_size='L=1',
    J1=1.0,
    J2=0.3,
    reps=10,
    maxiter=5000,
    num_seeds=4,
    num_processes=4,
    save_results=True
)

# 결과 확인
print(f"E0 (ED):  {results['ED']['E0']:.8f}")
print(f"E0 (VQD): {results['VQD']['E0']:.8f}")
print(f"Difference: {results['diff']['E0']:.8f}")
```

### Backward compatibility 함수

```python
from verify_ed_vs_vqd import compare_ed_vqd_L1, compare_ed_vqd_L2, compare_ed_vqd_L4

# L=1 lattice
results, paths = compare_ed_vqd_L1(J1=1.0, J2=0.3, reps=10, maxiter=5000, num_seeds=4)

# L=2 lattice
results, paths = compare_ed_vqd_L2(J1=1.0, J2=0.3, reps=10, maxiter=5000, num_seeds=8)

# L=4 lattice
results, paths = compare_ed_vqd_L4(J1=1.0, J2=0.3, reps=15, maxiter=10000, num_seeds=8)
```

## 출력 결과

### 콘솔 출력 예시
```
======================================================================
Running ED vs VQD comparison for L=1
Parameters: J1=1.0, J2=0.3, reps=10, maxiter=5000
Multi-seed: 4 seeds, 4 processes
======================================================================

[1] Building Hamiltonian...
    Lattice: L=1
    Number of qubits: 8
    Number of Pauli terms: 36

[2] Running Exact Diagonalization (ED)...
    E0 (ED) = -3.42306796
    E1 (ED) = -2.93106956
    E2 (ED) = -2.76639141

[3] Running VQD with multi-seed parallel optimization...
    Using 4 seeds per level, 4 parallel processes
    Optimizing 3 energy levels sequentially...

    Level 0: Running 4 parallel optimizations...
      Best energy: -3.42306789 (seed=1002)
      Energy range: [-3.42306789, -3.41234567]

    Level 1: Running 4 parallel optimizations...
      Best energy: -2.93106950 (seed=2001)
      Energy range: [-2.93106950, -2.92345678]

    Level 2: Running 4 parallel optimizations...
      Best energy: -2.76639135 (seed=3003)
      Energy range: [-2.76639135, -2.75678901]

======================================================================
COMPARISON RESULTS
======================================================================
...
```

### 저장 파일

결과는 `./results/ed_vqd_[lattice]_[timestamp]/` 디렉토리에 저장됩니다:

1. **comparison.pkl**: Python pickle 형식 (전체 결과 객체)
2. **comparison.csv**: CSV 형식 (표 형태)
3. **comparison.txt**: 텍스트 형식 (사람이 읽기 쉬운 형태)

## 성능 최적화 팁

### 1. Seed 개수 선택
- **적은 seed (2-4개)**: 빠른 테스트용
- **중간 seed (4-8개)**: 일반적인 사용
- **많은 seed (8-16개)**: 높은 정확도가 필요한 경우

### 2. 프로세스 개수 선택
- CPU 코어 수만큼 설정하는 것이 일반적
- 메모리가 충분하면 코어 수보다 많이 설정 가능
- 디버깅 시에는 `num_processes=1`로 순차 실행

### 3. Lattice 크기별 권장 설정

| Lattice | reps | maxiter | num_seeds | num_processes |
|---------|------|---------|-----------|---------------|
| L=1 | 10 | 5000 | 4 | 4 |
| L=2 | 10-15 | 5000-10000 | 8 | 8 |
| L=4 | 15-20 | 10000-20000 | 8-16 | 8-16 |

## 주의사항

1. **메모리 사용량**: 프로세스 개수가 많을수록 메모리 사용량 증가
2. **실행 시간**: `num_seeds × maxiter × k_levels` 에 비례 (병렬 처리로 단축)
3. **결과 재현성**: 같은 seed를 사용하면 같은 결과를 얻을 수 있음

## 문제 해결

### 메모리 부족
```bash
# 프로세스 개수 줄이기
python verify_ed_vs_vqd.py L=2 1.0 0.3 10 5000 4 2
```

### 너무 느린 실행
```bash
# maxiter 줄이기 또는 reps 줄이기
python verify_ed_vs_vqd.py L=1 1.0 0.3 5 1000 4 4
```

### 결과가 정확하지 않음
```bash
# num_seeds, reps, maxiter 늘리기
python verify_ed_vs_vqd.py L=1 1.0 0.3 15 10000 8 8
```

