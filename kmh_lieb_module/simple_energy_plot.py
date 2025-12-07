import pandas as pd
import matplotlib.pyplot as plt
import re

# CSV 파일 읽기
df = pd.read_csv('results/ed_j2_sweep_L1/summary_all_j2.csv')

# S_tot 정보 추출 함수
def get_stot_info(j2_value):
    try:
        with open(f'results/ed_j2_sweep_L1/J2_{j2_value:.2f}/output.txt', 'r') as f:
            content = f.read()
        
        stot_info = {}
        for i in range(6):
            pattern = f'E{i} = [-0-9.]+.*S_tot: ([-0-9.]+)'
            match = re.search(pattern, content)
            if match:
                stot_info[f'E{i}'] = abs(float(match.group(1))) < 0.5
        return stot_info
    except:
        return {}

# 플롯 생성
fig, ax = plt.subplots(figsize=(10, 6))

# 에너지 레벨별 색상
colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown']

for i, energy_level in enumerate(['E0', 'E1', 'E2', 'E3', 'E4', 'E5']):
    for _, row in df.iterrows():
        j2 = row['J2']
        energy = row[energy_level]
        
        # S_tot 정보
        stot_info = get_stot_info(j2)
        is_s0 = stot_info.get(energy_level, False)
        
        # S=0은 원형, S=1은 삼각형
        marker = 'o' if is_s0 else '^'
        
        ax.scatter(j2, energy, c=colors[i], marker=marker, s=50,
                  label=f'{energy_level}' if j2 == df['J2'].iloc[0] else "")

ax.set_xlabel('J2')
ax.set_ylabel('Energy')
ax.set_title('Energy Levels vs J2')
ax.legend()
ax.grid(True, alpha=0.3)
plt.show()