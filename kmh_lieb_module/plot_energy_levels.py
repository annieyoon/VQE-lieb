import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# CSV 파일 읽기
df = pd.read_csv('results/ed_j2_sweep_L1/summary_all_j2.csv')

# 개별 output 파일에서 S_tot 정보 추출
def get_stot_info(j2_value):
    """각 J2 값에 대해 output.txt에서 S_tot 정보 추출"""
    try:
        with open(f'results/ed_j2_sweep_L1/J2_{j2_value:.2f}/output.txt', 'r') as f:
            content = f.read()
        
        stot_info = {}
        for i in range(6):  # E0 to E5
            # E{i}_exact 라인 찾기
            import re
            pattern = f'E{i}_exact = [-0-9.]+.*S_tot=([-0-9.]+)'
            match = re.search(pattern, content)
            if match:
                stot_info[f'E{i}'] = abs(float(match.group(1))) < 0.5  # S_tot ≈ 0이면 True
        return stot_info
    except:
        return {}

# 플롯 생성
fig, ax = plt.subplots(figsize=(10, 8))

# 각 에너지 레벨에 대해 플롯
energy_cols = ['E0', 'E1', 'E2', 'E3', 'E4', 'E5']
colors_s0 = ['red', 'blue', 'green', 'orange', 'purple', 'brown']
colors_s1 = ['lightcoral', 'lightblue', 'lightgreen', 'moccasin', 'plum', 'tan']

for i, col in enumerate(energy_cols):
    for _, row in df.iterrows():
        j2 = row['J2']
        energy = row[col]
        
        # S_tot 정보 가져오기
        stot_info = get_stot_info(j2)
        is_s0 = stot_info.get(col, False)  # 기본값은 S_tot=1
        
        color = colors_s0[i] if is_s0 else colors_s1[i]
        marker = 'o' if is_s0 else '^'
        
        ax.scatter(j2, energy, c=color, marker=marker, s=50, 
                  label=f'{col} (S=0)' if is_s0 and j2 == df['J2'].iloc[0] else 
                        f'{col} (S=1)' if not is_s0 and j2 == df['J2'].iloc[0] else "")

ax.set_xlabel('J2')
ax.set_ylabel('Energy')
ax.set_title('Energy Levels vs J2 (L=1 Lattice)')
ax.grid(True, alpha=0.3)
ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

plt.tight_layout()
plt.show()