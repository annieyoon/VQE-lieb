#!/usr/bin/env python3
"""
Infidelity 계산 및 추가 스크립트

각 CSV 파일에 대해 infidelity를 계산하고 새로운 열로 추가합니다.
또한 첫 번째 행에 실제 에너지 값을 추가합니다.

Infidelity 정의: 1 - F
여기서 F = (구한 에너지 - 실제 에너지) / 실제 에너지
"""

import csv
from pathlib import Path

# 실제 에너지 값
EXACT_ENERGIES = {
    'E0': -3.28077641,
    'E1': -2.82072051,
    'E2': -2.00000000
}

# 파일 경로
WORKSPACE_DIR = Path(__file__).parent

# 먼저 현재 디렉토리에서 찾고, 없으면 results 폴더에서 찾기
def find_csv_files():
    """CSV 파일 위치 찾기"""
    csv_files = {}

    for level in ['E0', 'E1', 'E2']:
        filename = f"J2_05_s0_{level}.csv"

        # 1. 현재 디렉토리에서 찾기
        path1 = WORKSPACE_DIR / filename
        if path1.exists():
            csv_files[level] = path1
            continue

        # 2. results 폴더에서 찾기
        results_dir = WORKSPACE_DIR / "kmh_lieb_module" / "results"
        for csv_path in results_dir.rglob(filename):
            csv_files[level] = csv_path
            break

    return csv_files

CSV_FILES = find_csv_files()


def calculate_infidelity(vqd_energy, exact_energy):
    """
    Infidelity 계산
    
    Parameters:
    -----------
    vqd_energy : float
        VQD로 구한 에너지
    exact_energy : float
        실제 에너지 (ED)
    
    Returns:
    --------
    float
        Infidelity = 1 - F = 1 - (vqd_energy - exact_energy) / exact_energy
    """
    F = (vqd_energy - exact_energy) / exact_energy
    infidelity = 1 - F
    return infidelity


def process_csv_file(csv_path, level):
    """
    CSV 파일을 읽어서 infidelity를 계산하고 업데이트

    Parameters:
    -----------
    csv_path : Path
        CSV 파일 경로
    level : str
        에너지 레벨 ('E0', 'E1', 'E2')
    """
    exact_energy = EXACT_ENERGIES[level]

    print(f"\n{'='*70}")
    print(f"Processing: {csv_path.name}")
    print(f"{'='*70}")
    print(f"Exact Energy ({level}): {exact_energy}")
    print()

    # CSV 파일 읽기
    rows = []
    with open(csv_path, 'r') as f:
        reader = csv.reader(f)
        for row in reader:
            rows.append(row)

    if len(rows) < 2:
        print("❌ Error: CSV file is empty or has no data rows")
        return

    # 이미 처리된 파일인지 확인 (Infidelity 열이 있는지 확인)
    if len(rows[0]) > 2 and 'Infidelity' in rows[0][2]:
        print("⚠ File already processed, skipping...")
        return

    # 새로운 데이터 준비
    new_rows = []

    # 첫 번째 행: 실제 에너지 정보 추가
    new_rows.append([f'Exact Energy ({level})', exact_energy, ''])
    new_rows.append([])  # 빈 행

    # 헤더 행: Infidelity 열 추가
    header = rows[0]
    new_header = header + ['Infidelity (1-F)']
    new_rows.append(new_header)

    # 데이터 행: Infidelity 계산 및 추가
    print(f"{'Reps':<10} {'VQD Energy':<20} {'Infidelity':<20}")
    print("-" * 50)

    for i in range(1, len(rows)):
        row = rows[i]
        if len(row) < 2 or not row[0].strip():  # 빈 행 건너뛰기
            continue

        try:
            reps = int(row[0])  # reps는 정수여야 함
            vqd_energy = float(row[1])

            # Infidelity 계산
            infidelity = calculate_infidelity(vqd_energy, exact_energy)

            # 새로운 행 생성
            new_row = [reps, vqd_energy, infidelity]
            new_rows.append(new_row)

            print(f"{reps:<10} {vqd_energy:<20.15f} {infidelity:<20.15e}")

        except (ValueError, IndexError) as e:
            # 헤더나 잘못된 형식의 행은 건너뛰기
            continue

    # CSV 파일 저장
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerows(new_rows)

    print()
    print(f"✅ Updated: {csv_path.name}")
    print(f"   Total data rows: {len(new_rows) - 3}")  # 헤더와 빈 행 제외


def main():
    """메인 함수"""
    print("="*70)
    print("Infidelity 계산 및 CSV 업데이트")
    print("="*70)
    print()
    print("Exact Energies:")
    for level, energy in EXACT_ENERGIES.items():
        print(f"  {level}: {energy}")
    print()
    print("Infidelity = 1 - F")
    print("F = (VQD Energy - Exact Energy) / Exact Energy")
    print()
    
    # 각 CSV 파일 처리
    for level, csv_path in CSV_FILES.items():
        if csv_path.exists():
            process_csv_file(csv_path, level)
        else:
            print(f"\n⚠ Warning: {csv_path.name} not found, skipping...")
    
    print()
    print("="*70)
    print("✅ All files processed!")
    print("="*70)


if __name__ == "__main__":
    main()

