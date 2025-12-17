"""
Pickle to CSV 변환 스크립트
VQD 결과 pickle 파일을 읽어서 CSV 파일로 변환합니다.

사용법:
    python 4-analyze-pkl-to-csv.py [pkl_file_path]

    pkl_file_path가 제공되지 않으면 아래 PKL_PATH를 사용합니다.
"""

import pickle
import csv
import numpy as np
import sys
from pathlib import Path

# ============================================================================
# 여기에 경로를 입력하세요 (명령줄 인자가 없을 때 사용됨)
# ============================================================================
PKL_PATH = "/home/annie/VQE-lieb/kmh_lieb_module/results/ed_vqd_L1_J2=0.5_s=0/e2_state.pkl"
# ============================================================================


def pkl_to_csv(pkl_path, output_csv=None):
    """
    Pickle 파일을 읽어서 CSV로 변환합니다.
    
    Parameters:
    -----------
    pkl_path : str
        읽을 pickle 파일 경로
    output_csv : str, optional
        출력 CSV 파일 경로 (None이면 자동 생성)
    """
    print("="*70)
    print("Pickle to CSV Converter")
    print("="*70)
    print(f"Input:  {pkl_path}")
    
    # Load pickle file
    try:
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)
    except Exception as e:
        print(f"❌ Error reading file: {e}")
        return
    
    # Auto-generate output path if not provided
    if output_csv is None:
        pkl_file = Path(pkl_path)
        output_csv = pkl_file.parent / f"{pkl_file.stem}.csv"
    
    print(f"Output: {output_csv}")
    print("="*70)
    
    # Determine file type and convert
    if 'energy_history' in data and 'lattice_size' in data:
        # This is an e0_state.pkl file
        convert_e0_state_to_csv(data, output_csv)
    elif 'VQD' in data and 'ED' in data and 'parameters' in data:
        # This is a comparison.pkl file
        convert_comparison_to_csv(data, output_csv)
    else:
        # Generic conversion
        convert_generic_to_csv(data, output_csv)
    
    print(f"\n✅ CSV file created: {output_csv}")
    print("="*70)


def convert_e0_state_to_csv(data, output_csv):
    """Convert e0_state.pkl to CSV"""
    print("\n📦 File type: E0 State")
    
    with open(output_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        
        # Header section
        writer.writerow(['=== E0 State Information ==='])
        writer.writerow(['Parameter', 'Value'])
        writer.writerow(['Lattice Size', data.get('lattice_size', 'N/A')])
        writer.writerow(['J1', data.get('J1', 'N/A')])
        writer.writerow(['J2', data.get('J2', 'N/A')])
        writer.writerow(['Reps', data.get('reps', 'N/A')])
        writer.writerow(['Max Iterations', data.get('maxiter', 'N/A')])
        writer.writerow(['Num Seeds', data.get('num_seeds', 'N/A')])
        writer.writerow(['Best Energy', data.get('energy', 'N/A')])
        writer.writerow(['Best Seed', data.get('seed', 'N/A')])
        writer.writerow(['Iterations Used', data.get('iterations', 'N/A')])
        writer.writerow([])
        
        # Energy history
        energy_history = data.get('energy_history', [])
        if energy_history:
            writer.writerow(['=== Energy History ==='])
            
            # Check if this is ground state (only iteration and energy) or excited state (with penalty)
            if energy_history and 'penalty' in energy_history[0]:
                writer.writerow(['Iteration', 'Energy', 'Penalty', 'Total Cost'])
                for h in energy_history:
                    writer.writerow([h['iteration'], h['energy'], h['penalty'], h['cost']])
            else:
                writer.writerow(['Iteration', 'Energy'])
                for h in energy_history:
                    writer.writerow([h['iteration'], h['energy']])
            writer.writerow([])
        
        # All seed results
        all_seed_results = data.get('all_seed_results', [])
        if all_seed_results:
            writer.writerow(['=== All Seed Results ==='])
            writer.writerow(['Seed', 'Energy', 'Iterations'])
            for result in all_seed_results:
                writer.writerow([result.get('seed', 'N/A'), 
                               result.get('energy', 'N/A'), 
                               result.get('iterations', 'N/A')])
            writer.writerow([])
        
        # Parameters (if small enough)
        params = data.get('params', None)
        if params is not None and isinstance(params, np.ndarray):
            writer.writerow(['=== Optimal Parameters ==='])
            writer.writerow(['Index', 'Value'])
            for i, p in enumerate(params):
                writer.writerow([i, p])
    
    print(f"   ✓ Lattice: {data.get('lattice_size', 'N/A')}")
    print(f"   ✓ Energy: {data.get('energy', 'N/A')}")
    print(f"   ✓ History length: {len(energy_history)} steps")
    print(f"   ✓ Num seeds: {len(all_seed_results)}")


def convert_comparison_to_csv(data, output_csv):
    """Convert comparison.pkl to CSV"""
    print("\n📦 File type: ED vs VQD Comparison")
    
    with open(output_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        
        # Parameters
        writer.writerow(['=== Parameters ==='])
        writer.writerow(['Parameter', 'Value'])
        params = data.get('parameters', {})
        for key, value in params.items():
            writer.writerow([key, value])
        writer.writerow([])
        
        # Energy comparison
        writer.writerow(['=== Energy Comparison ==='])
        writer.writerow(['Level', 'ED Energy', 'VQD Energy', 'Difference', 'Relative Error (%)'])
        
        ed = data.get('ED', {})
        vqd = data.get('VQD', {})
        diff = data.get('diff', {})
        
        for level in ['E0', 'E1', 'E2']:
            ed_val = ed.get(level, 'N/A')
            vqd_val = vqd.get(level, 'N/A')
            diff_val = diff.get(level, 'N/A')
            
            if isinstance(ed_val, (int, float)) and isinstance(diff_val, (int, float)):
                rel_error = (diff_val / abs(ed_val)) * 100 if ed_val != 0 else 'N/A'
            else:
                rel_error = 'N/A'
            
            writer.writerow([level, ed_val, vqd_val, diff_val, rel_error])
        
        writer.writerow([])
        writer.writerow(['Pass/Fail', 'PASS' if data.get('pass', False) else 'FAIL'])
        writer.writerow([])
        
        # Optimization history for each level
        opt_history = vqd.get('optimization_history', [])
        if opt_history:
            for level_idx, level_data in enumerate(opt_history):
                writer.writerow([f'=== Level {level_idx} Optimization History ==='])
                
                energy_history = level_data.get('energy_history', [])
                if energy_history:
                    if 'penalty' in energy_history[0]:
                        writer.writerow(['Iteration', 'Energy', 'Penalty', 'Total Cost'])
                        for h in energy_history:
                            writer.writerow([h['iteration'], h['energy'], h['penalty'], h['cost']])
                    else:
                        writer.writerow(['Iteration', 'Energy'])
                        for h in energy_history:
                            writer.writerow([h['iteration'], h['energy']])
                writer.writerow([])
    
    print(f"   ✓ Lattice: {params.get('lattice', 'N/A')}")
    print(f"   ✓ Pass: {data.get('pass', False)}")
    print(f"   ✓ Levels: {len(opt_history)}")


def convert_generic_to_csv(data, output_csv):
    """Convert generic pickle to CSV (fallback)"""
    print("\n📦 File type: Generic")
    
    with open(output_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Key', 'Value', 'Type'])
        
        def write_dict_recursive(d, prefix=''):
            for key, value in d.items():
                full_key = f"{prefix}.{key}" if prefix else key
                
                if isinstance(value, dict):
                    writer.writerow([full_key, '<dict>', 'dict'])
                    write_dict_recursive(value, full_key)
                elif isinstance(value, (list, tuple)):
                    writer.writerow([full_key, f'<{type(value).__name__} len={len(value)}>', type(value).__name__])
                elif isinstance(value, np.ndarray):
                    writer.writerow([full_key, f'<array shape={value.shape}>', 'ndarray'])
                else:
                    writer.writerow([full_key, value, type(value).__name__])
        
        if isinstance(data, dict):
            write_dict_recursive(data)
        else:
            writer.writerow(['data', data, type(data).__name__])
    
    print(f"   ✓ Generic conversion completed")


if __name__ == "__main__":
    # 명령줄 인자가 있으면 그것을 사용, 없으면 PKL_PATH 사용
    if len(sys.argv) > 1:
        pkl_path = sys.argv[1]
    else:
        pkl_path = PKL_PATH

    pkl_to_csv(pkl_path)

