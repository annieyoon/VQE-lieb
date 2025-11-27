# ED vs VQD 검증 스크립트 업데이트

## 변경 사항

`verify_ed_vs_vqd.py` 스크립트가 **L=1, L=2, L=4** 모든 격자 크기를 지원하도록 업데이트되었습니다.

### 주요 개선사항

1. **다중 격자 지원**: L=1, L=2, L=4 모두 지원
2. **통합 인터페이스**: 단일 함수 `compare_ed_vqd()`로 모든 격자 처리
3. **명령줄 인터페이스**: 커맨드라인에서 격자 크기 선택 가능
4. **하위 호환성**: 기존 `compare_ed_vqd_L1()` 함수 유지

### 새로운 기능

#### 1. `get_lattice_config(lattice_size)`
각 격자 크기에 맞는 설정을 자동으로 반환:
- 격자 위치 (pos)
- 엣지 (edges)
- Mixer layers
- VBS 페어링 (pairs)

#### 2. `compare_ed_vqd(lattice_size, ...)`
통합 비교 함수:
```python
compare_ed_vqd('L=1', J1=1.0, J2=0.3, reps=5)
compare_ed_vqd('L=2', J1=1.0, J2=0.3, reps=3)
compare_ed_vqd('L=4', J1=1.0, J2=0.3, reps=2)
```

#### 3. 편의 함수
```python
compare_ed_vqd_L1(J1=1.0, J2=0.3, reps=5)  # 기존 함수 (하위 호환)
compare_ed_vqd_L2(J1=1.0, J2=0.3, reps=3)  # 새로운 함수
compare_ed_vqd_L4(J1=1.0, J2=0.3, reps=2)  # 새로운 함수
```

## 빠른 시작

### 1. 커맨드라인 사용

```bash
# L=1 격자 (기본값)
python verify_ed_vs_vqd.py

# L=2 격자
python verify_ed_vs_vqd.py L=2

# L=4 격자
python verify_ed_vs_vqd.py L=4

# 파라미터 지정
python verify_ed_vs_vqd.py L=2 1.0 0.5 3
```

### 2. Python 코드에서 사용

```python
from verify_ed_vs_vqd import compare_ed_vqd

# L=2 격자 테스트
results, save_paths = compare_ed_vqd('L=2', J1=1.0, J2=0.3, reps=3)

# 결과 확인
print(f"E0 error: {results['diff']['E0']:.6e}")
print(f"Status: {'PASS' if results['pass'] else 'FAIL'}")
```

### 3. 모든 격자 테스트

```bash
# 테스트 스크립트 실행
python test_verify_all_lattices.py

# 또는 특정 격자만
python test_verify_all_lattices.py L=2 1.0 0.3 3
```

## 파일 구조

```
kmh_lieb_module/
├── verify_ed_vs_vqd.py              # 메인 검증 스크립트 (업데이트됨)
├── test_verify_all_lattices.py      # 테스트 스크립트 (새로 추가)
├── VERIFY_ED_VQD_USAGE.md           # 상세 사용 가이드 (새로 추가)
└── README_VERIFY_ED_VQD.md          # 이 파일
```

## L=4 Mixer Layers 설정

L=4 격자를 위한 mixer layers가 새로 정의되었습니다:

```python
mixer_layers = [
    # Layer 1: Horizontal and vertical pairs
    [(0,1), (2,3), (4,7), (5,8), (6,10), (9,10), (11,12), 
     (13,16), (14,17), (15,19), (17,18), (19,20)],
    
    # Layer 2: Cross connections
    [(0,5), (1,2), (2,6), (3,4), (4,7), (6,9), (7,12), 
     (8,9), (10,11), (12,15), (13,14), (16,17), (18,19)],
    
    # Layer 3: Diagonal connections
    [(5,8), (6,10), (9,13), (10,14), (11,15), (14,18)]
]
```

## 성능 가이드

| 격자 | Qubits | Hilbert 차원 | 예상 시간 | 권장 reps |
|------|--------|--------------|-----------|-----------|
| L=1  | 8      | 256          | 1-2분     | 3-5       |
| L=2  | 13     | 8,192        | 5-10분    | 2-3       |
| L=4  | 21     | 2,097,152    | 20-30분   | 2         |

## 출력 예시

```
======================================================================
ED vs VQD Comparison for L=2 Lattice
Parameters: J1=1.0, J2=0.3, reps=3
======================================================================

[1] Building Hamiltonian...
    Lattice: L=2
    Number of qubits: 13
    Number of Pauli terms: 52

[2] Running Exact Diagonalization (ED)...
    E0 (ED) = -8.12345678
    E1 (ED) = -7.23456789
    E2 (ED) = -6.34567890
    Gap (E1-E0) = 0.88888889

[3] Running VQD...
    Level 0: Completed (1234 evaluations)
    Level 1: Completed (987 evaluations)
    Level 2: Completed (876 evaluations)
    
    E0 (VQD) = -8.12345123
    E1 (VQD) = -7.23456234
    E2 (VQD) = -6.34567345

======================================================================
COMPARISON RESULTS
======================================================================
...
✅ PASS: VQD results match ED within tolerance!
```

## 문제 해결

자세한 문제 해결 방법은 `VERIFY_ED_VQD_USAGE.md`를 참조하세요.

## 참고 자료

- 상세 사용 가이드: `VERIFY_ED_VQD_USAGE.md`
- 테스트 스크립트: `test_verify_all_lattices.py`
- 메인 모듈: `kmh_j1j2_lieb_minimal.py`

