#!/usr/bin/env python3
"""
Best Energy 수집 스크립트

ed_vqd_L1_J2=0.5_s=0_reps=* 폴더들의 CSV 파일에서 Best Energy 값을 읽어서
reps별로 정리하여 CSV 파일로 저장합니다.

출력 파일:
- J2_05_s0_E0.csv: e0_state.csv의 Best Energy 값들
- J2_05_s0_E1.csv: e1_state.csv의 Best Energy 값들
- J2_05_s0_E2.csv: e2_state.csv의 Best Energy 값들
"""

import csv
import re
from pathlib import Path
from collections import defaultdict

# 설정
RESULTS_DIR = Path(__file__).parent / "kmh_lieb_module" / "results"
PATTERN = "ed_vqd_L1_J2=0.5_s=0_reps=*"
OUTPUT_DIR = Path(__file__).parent


def extract_reps_number(dirname):
    """디렉토리 이름에서 reps 번호 추출"""
    match = re.search(r'reps=(\d+)', dirname)
    if match:
        return int(match.group(1))
    return None


def read_best_energy_from_csv(csv_path):
    """CSV 파일에서 Best Energy 값 읽기"""
    try:
        with open(csv_path, 'r') as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) >= 2 and row[0] == 'Best Energy':
                    return float(row[1])
    except Exception as e:
        print(f"   ⚠ Error reading {csv_path}: {e}")
    return None


def collect_energies():
    """모든 폴더에서 에너지 값 수집"""
    print("="*70)
    print("Best Energy 수집 스크립트")
    print("="*70)
    print(f"Results Dir: {RESULTS_DIR}")
    print()
    
    # 각 에너지 레벨별로 데이터 저장
    # energy_data[level] = [(reps, energy), ...]
    energy_data = {
        'E0': [],
        'E1': [],
        'E2': []
    }
    
    # 패턴에 맞는 모든 디렉토리 찾기
    matching_dirs = sorted(RESULTS_DIR.glob("ed_vqd_L1_J2=0.5_s=0_reps=*"))
    
    if not matching_dirs:
        print("❌ No matching directories found!")
        return
    
    print(f"Found {len(matching_dirs)} directories\n")
    
    # 각 디렉토리 처리
    for dir_path in matching_dirs:
        reps = extract_reps_number(dir_path.name)
        if reps is None:
            print(f"⚠ Skipping {dir_path.name}: cannot extract reps number")
            continue
        
        print(f"📁 Processing: {dir_path.name} (reps={reps})")
        
        # e0, e1, e2 각각 처리
        for level in ['e0', 'e1', 'e2']:
            csv_file = dir_path / f"{level}_state.csv"
            
            if csv_file.exists():
                energy = read_best_energy_from_csv(csv_file)
                if energy is not None:
                    energy_data[level.upper()].append((reps, energy))
                    print(f"   ✓ {level}: {energy}")
                else:
                    print(f"   ✗ {level}: Failed to read energy")
            else:
                print(f"   - {level}: File not found")
        
        print()
    
    # 결과를 CSV 파일로 저장
    print("="*70)
    print("Saving results to CSV files...")
    print("="*70)
    
    for level, data in energy_data.items():
        if not data:
            print(f"⚠ No data for {level}, skipping...")
            continue
        
        # reps 순서로 정렬
        data.sort(key=lambda x: x[0])
        
        # CSV 파일 저장
        output_file = OUTPUT_DIR / f"J2_05_s0_{level}.csv"
        
        with open(output_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['reps', 'Best Energy'])
            for reps, energy in data:
                writer.writerow([reps, energy])
        
        print(f"✅ {output_file.name}: {len(data)} entries")
        print(f"   Reps range: {data[0][0]} - {data[-1][0]}")
    
    print("="*70)
    print("✅ Complete!")
    print("="*70)


if __name__ == "__main__":
    collect_energies()

