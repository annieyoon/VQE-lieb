# ED vs VQD 검증 스크립트 사용 가이드

## 개요
`verify_ed_vs_vqd.py` 스크립트는 Exact Diagonalization (ED)와 Variational Quantum Deflation (VQD) 결과를 비교하여 VQD 구현의 정확성을 검증합니다.

**지원 격자 크기:**
- `L=1`: 8 qubits
- `L=2`: 13 qubits  
- `L=4`: 21 qubits

## 사용 방법

### 1. 기본 사용법 (Python 스크립트로 실행)

```bash
# L=1 격자 (기본값)
python verify_ed_vs_vqd.py

# L=2 격자
python verify_ed_vs_vqd.py L=2

# L=4 격자
python verify_ed_vs_vqd.py L=4
```

### 2. 파라미터 지정

```bash
# 형식: python verify_ed_vs_vqd.py [lattice_size] [J1] [J2] [reps]
python verify_ed_vs_vqd.py L=1 1.0 0.3 5
python verify_ed_vs_vqd.py L=2 1.0 0.5 3
python verify_ed_vs_vqd.py L=4 1.0 0.2 2
```

**파라미터 설명:**
- `lattice_size`: 격자 크기 ('L=1', 'L=2', 'L=4')
- `J1`: Nearest-neighbor coupling (기본값: 1.0)
- `J2`: Next-nearest-neighbor coupling (기본값: 0.3)
- `reps`: VQD ansatz depth (기본값: 3)

### 3. Python 코드에서 직접 호출

```python
from verify_ed_vs_vqd import compare_ed_vqd, compare_ed_vqd_L1, compare_ed_vqd_L2, compare_ed_vqd_L4

# 방법 1: 통합 함수 사용
results, save_paths = compare_ed_vqd('L=1', J1=1.0, J2=0.3, reps=5)
results, save_paths = compare_ed_vqd('L=2', J1=1.0, J2=0.3, reps=3)
results, save_paths = compare_ed_vqd('L=4', J1=1.0, J2=0.3, reps=2)

# 방법 2: 개별 함수 사용 (편의 함수)
results, save_paths = compare_ed_vqd_L1(J1=1.0, J2=0.3, reps=5)
results, save_paths = compare_ed_vqd_L2(J1=1.0, J2=0.3, reps=3)
results, save_paths = compare_ed_vqd_L4(J1=1.0, J2=0.3, reps=2)

# 결과 저장 위치 지정
results, save_paths = compare_ed_vqd('L=2', J1=1.0, J2=0.3, reps=3, 
                                      results_dir='./my_results')
```

## 출력 결과

### 1. 콘솔 출력
스크립트 실행 시 다음 정보가 출력됩니다:
- Hamiltonian 정보 (qubit 수, Pauli term 수)
- ED 결과 (E0, E1, E2 에너지)
- VQD 최적화 진행 상황
- VQD 결과 (E0, E1, E2 에너지)
- 비교 결과 (차이, 상대 오차)
- PASS/FAIL 판정

### 2. 저장 파일
결과는 `results/ed_vqd_[lattice]_[timestamp]/` 디렉토리에 저장됩니다:

- `comparison.pkl`: Python pickle 형식 (전체 데이터)
- `comparison.csv`: CSV 형식 (표 형태)
- `comparison.txt`: 텍스트 형식 (사람이 읽기 쉬운 형태)

## 예제

### 예제 1: L=1 격자 기본 검증
```bash
python verify_ed_vs_vqd.py L=1 1.0 0.3 5
```

### 예제 2: L=2 격자 다양한 J2 값 테스트
```python
from verify_ed_vs_vqd import compare_ed_vqd_L2

for J2 in [0.1, 0.2, 0.3, 0.4, 0.5]:
    print(f"\n=== Testing J2={J2} ===")
    results, _ = compare_ed_vqd_L2(J1=1.0, J2=J2, reps=3)
    if results['pass']:
        print(f"✅ PASS for J2={J2}")
    else:
        print(f"❌ FAIL for J2={J2}")
```

### 예제 3: L=4 격자 깊이 수렴 테스트
```python
from verify_ed_vs_vqd import compare_ed_vqd_L4

for reps in [1, 2, 3, 4, 5]:
    print(f"\n=== Testing reps={reps} ===")
    results, _ = compare_ed_vqd_L4(J1=1.0, J2=0.3, reps=reps)
    print(f"E0 error: {results['diff']['E0']:.6f}")
    print(f"E1 error: {results['diff']['E1']:.6f}")
    print(f"E2 error: {results['diff']['E2']:.6f}")
```

## 주의사항

1. **계산 시간**: 격자 크기가 클수록 계산 시간이 증가합니다
   - L=1: ~1-2분
   - L=2: ~5-10분
   - L=4: ~20-30분 (시스템에 따라 다름)

2. **메모리 사용**: ED는 전체 Hilbert 공간을 다루므로 큰 격자에서는 메모리 사용량이 많습니다
   - L=1: 2^8 = 256 차원
   - L=2: 2^13 = 8,192 차원
   - L=4: 2^21 = 2,097,152 차원

3. **수렴 기준**: 기본 tolerance는 1e-3입니다. 필요시 코드에서 수정 가능합니다.

4. **VQD 파라미터**: 
   - `reps`가 클수록 정확도가 높아지지만 계산 시간이 증가합니다
   - L=4의 경우 reps=2-3 정도가 적절합니다

## 문제 해결

### VQD가 수렴하지 않는 경우
- `reps` 값을 증가시켜보세요
- `maxiter` 값을 증가시켜보세요 (코드 내 기본값: 5000)

### 메모리 부족 오류
- L=4는 많은 메모리를 필요로 합니다 (최소 8GB RAM 권장)
- 더 작은 격자 크기로 테스트해보세요

### 결과가 FAIL인 경우
- Ansatz 구조가 적절한지 확인
- `reps` 값을 증가시켜 더 깊은 회로 사용
- J1, J2 파라미터가 올바른지 확인

