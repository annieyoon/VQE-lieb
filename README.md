# VQE-lieb

## `kmh_lieb_module`
- `kmh_j1j2_lieb.py`: 가장 기본 (모듈) (정우진씨 코드 based)
- `kmh_j1j2_lieb_demo.py`: kmh_j1j2_lieb.py를 한개씩 돌려보는거
- `kmh_j1j2_lieb_correlation.py`: 실제로 계산해서 correlation 구하는 함수들이 정의된 모듈
- `kmh_j1j2_lieb_correlation_test.py`: kmh_j1j2_lieb_correlation.py 불러와서 실제로 데이터 얻는 파일

### Todo List
- [X] `kmh_j1j2_lieb_correlation_test.py`: 데이터 csv 파일로 뽑기
- [X] `kmh_j1j2_lieb.py` : NNN 위치 변경
- [ ] `kmh_j1j2_lieb.py` : ansatz 교체해야함!
- [X] ED 결과랑 차이 확인해서 안나오게.... ㅠㅠ
    - 이제는 잘 나옴!
- [ ] 근데 def run_and_save_demo_L1_seokhun_SLSQP 에서 저장기능 넣어야함.
- [ ] pickle 잘 되는지 확인
    - statevector 뽑아서 H|psi> = E|psi> 나오는지 확인.
- [ ] L4까지 만들고 돌리고 끝


## `vqeL2sweep`
