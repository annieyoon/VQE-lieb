"""
Energy vs Step 플롯 스크립트
VQD 최적화 과정에서 에너지가 step에 따라 어떻게 변하는지 시각화합니다.
"""

import pickle
import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def plot_energy_vs_step(pkl_path, reference_energy=None, output_path=None, show_plot=True):
    """
    Pickle 파일에서 에너지 히스토리를 읽어서 플롯합니다.
    
    Parameters:
    -----------
    pkl_path : str
        읽을 pickle 파일 경로
    reference_energy : float, optional
        참값 에너지 (점선으로 표시)
    output_path : str, optional
        플롯을 저장할 경로 (None이면 저장하지 않음)
    show_plot : bool
        플롯을 화면에 표시할지 여부
    """
    print("="*70)
    print(f"Plotting Energy vs Step")
    print(f"File: {pkl_path}")
    print("="*70)
    
    # Load pickle file
    try:
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)
    except Exception as e:
        print(f"❌ Error reading file: {e}")
        return
    
    # Extract energy history
    energy_history = None
    all_seed_results = None
    
    # Check if this is an e0_state.pkl file
    if 'energy_history' in data:
        energy_history = data['energy_history']
        all_seed_results = data.get('all_seed_results', None)
        lattice = data.get('lattice_size', 'Unknown')
        J1 = data.get('J1', 'Unknown')
        J2 = data.get('J2', 'Unknown')
        reps = data.get('reps', 'Unknown')
        best_energy = data.get('energy', None)
        level = 0  # E0 file
    # Check if this is a comparison.pkl file
    elif 'VQD' in data and 'optimization_history' in data['VQD']:
        opt_history = data['VQD']['optimization_history']
        lattice = data['parameters']['lattice']
        J1 = data['parameters']['J1']
        J2 = data['parameters']['J2']
        reps = data['parameters']['reps']
        
        # Ask user which level to plot
        print(f"\nAvailable energy levels: 0 to {len(opt_history)-1}")
        level = int(input("Which level to plot? (0=ground, 1=1st excited, 2=2nd excited): "))
        
        if level >= len(opt_history):
            print(f"❌ Error: Level {level} not found in data")
            return
        
        energy_history = opt_history[level].get('energy_history', [])
        all_seed_results = opt_history[level].get('all_seed_results', None)
        best_energy = opt_history[level].get('energy', None)
    else:
        print("❌ Error: No energy history found in pickle file")
        print("   This file may have been created with an older version of verify_ed_vs_vqd.py")
        return
    
    if not energy_history:
        print("❌ Error: Energy history is empty")
        return
    
    print(f"\n📊 Data Info:")
    print(f"   Lattice: {lattice}")
    print(f"   J1={J1}, J2={J2}, reps={reps}")
    print(f"   Energy level: {level}")
    print(f"   Best energy: {best_energy:.8f}" if best_energy else "   Best energy: Unknown")
    print(f"   History length: {len(energy_history)} steps")
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Extract iterations and energies
    iterations = [h['iteration'] for h in energy_history]
    energies = [h['energy'] for h in energy_history]
    
    # Plot main energy curve
    ax.plot(iterations, energies, 'b-', linewidth=2, label='VQD Energy', alpha=0.8)
    
    # Plot reference energy if provided
    if reference_energy is not None:
        ax.axhline(y=reference_energy, color='r', linestyle='--', linewidth=2, 
                   label=f'Reference (ED): {reference_energy:.6f}', alpha=0.7)
    
    # Plot final energy
    if best_energy is not None:
        ax.axhline(y=best_energy, color='g', linestyle=':', linewidth=2,
                   label=f'Final VQD: {best_energy:.6f}', alpha=0.7)
    
    # Plot all seed results if available
    if all_seed_results and len(all_seed_results) > 1:
        print(f"\n   Plotting {len(all_seed_results)} seed results...")
        for i, seed_result in enumerate(all_seed_results):
            seed_history = seed_result.get('energy_history', [])
            if seed_history:
                seed_iters = [h['iteration'] for h in seed_history]
                seed_energies = [h['energy'] for h in seed_history]
                seed_num = seed_result.get('seed', i)
                is_best = (seed_result.get('energy') == best_energy)
                
                if is_best:
                    ax.plot(seed_iters, seed_energies, linewidth=2.5,
                           label=f'Seed {seed_num} (best)', alpha=0.9)
                else:
                    ax.plot(seed_iters, seed_energies, linewidth=1,
                           label=f'Seed {seed_num}', alpha=0.4)

    # Labels and title
    ax.set_xlabel('Iteration', fontsize=14, fontweight='bold')
    ax.set_ylabel('Energy', fontsize=14, fontweight='bold')

    title = f'VQD Energy Optimization (Level {level})\n'
    title += f'Lattice={lattice}, J1={J1}, J2={J2}, reps={reps}'
    ax.set_title(title, fontsize=16, fontweight='bold')

    # Grid
    ax.grid(True, alpha=0.3, linestyle='--')

    # Legend
    ax.legend(loc='best', fontsize=10, framealpha=0.9)

    # Tight layout
    plt.tight_layout()

    # Save if output path provided
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"\n✅ Plot saved to: {output_path}")

    # Show plot
    if show_plot:
        plt.show()

    print("\n" + "="*70)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python analyze_plot_energy_vs_step.py <pkl_file> [reference_energy] [output_file]")
        print("\nExamples:")
        print("  # Plot E0 optimization:")
        print("  python analyze_plot_energy_vs_step.py results/ed_vqd_L1_xxx/e0_state.pkl")
        print("")
        print("  # Plot with reference energy (E1 = -2.931070):")
        print("  python analyze_plot_energy_vs_step.py results/ed_vqd_L1_xxx/e0_state.pkl -2.931070")
        print("")
        print("  # Plot and save to file:")
        print("  python analyze_plot_energy_vs_step.py results/ed_vqd_L1_xxx/e0_state.pkl -2.931070 energy_plot.png")
        print("")
        print("  # Plot from comparison.pkl (will ask which level):")
        print("  python analyze_plot_energy_vs_step.py results/ed_vqd_L1_xxx/comparison.pkl")
        sys.exit(1)

    pkl_path = sys.argv[1]
    reference_energy = float(sys.argv[2]) if len(sys.argv) > 2 else None
    output_path = sys.argv[3] if len(sys.argv) > 3 else None

    # Auto-generate output path if not provided
    if output_path is None:
        pkl_file = Path(pkl_path)
        output_path = pkl_file.parent / f"{pkl_file.stem}_energy_plot.png"
        print(f"Auto-generated output path: {output_path}")

    plot_energy_vs_step(pkl_path, reference_energy, output_path, show_plot=True)


