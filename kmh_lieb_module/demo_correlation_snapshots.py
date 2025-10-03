#!/usr/bin/env python3
"""
Demo script for generating correlation heatmaps at every 50 steps during VQD optimization for J2=0.22
"""

from correlation_snapshots_J2 import generate_correlation_snapshots, plot_optimization_summary

def main():
    """
    Generate correlation heatmaps for J2=0.22 with snapshots every 50 steps
    """
    print("=" * 60)
    print("Generating Correlation Snapshots for J2=0.22")
    print("=" * 60)
    
    # Parameters
    J2_target = 0.4
    J1 = 1.0
    reps = 3  # ansatz repetitions
    snapshot_interval = 50  # snapshot every 50 optimization steps
    save_dir = f"correlation_snapshots_J2_{J2_target:.2f}"
    lattice_size = "L1"  # Can change to "L2" or "L4" for larger lattices
    
    print(f"Configuration:")
    print(f"  J2 = {J2_target}")
    print(f"  J1 = {J1}")
    print(f"  Ansatz reps = {reps}")
    print(f"  Snapshot interval = {snapshot_interval} steps")
    print(f"  Lattice = {lattice_size}")
    print(f"  Save directory = {save_dir}")
    print()
    
    try:
        # Generate snapshots and correlation heatmaps
        results, snapshots = generate_correlation_snapshots(
            J2=J2_target,
            J1=J1,
            reps=reps,
            snapshot_interval=snapshot_interval,
            save_dir=save_dir,
            lattice_size=lattice_size
        )
        
        # Plot optimization summary showing energy vs step
        plot_optimization_summary(
            snapshots, 
            J2=J2_target, 
            save_dir=save_dir
        )
        
        # Print summary
        print()
        print("=" * 60)
        print("RESULTS SUMMARY")
        print("=" * 60)
        print(f"Final ground state energy: {results['energies'][0]:.8f}")
        print(f"Total optimization steps: {snapshots[-1]['step'] + 1}")
        print(f"Total snapshots captured: {len(snapshots)}")
        print(f"Energy improvement: {snapshots[0]['energy']:.6f} → {snapshots[-1]['energy']:.6f}")
        print(f"All heatmaps saved to: {save_dir}/")
        print()
        print("Files generated:")
        print(f"  - {len(snapshots)} correlation heatmap PNG files")
        print(f"  - optimization_summary_J2_{J2_target:.2f}.png")
        
        # Show energy progression at key snapshots
        print(f"\nEnergy progression (first 5 and last 5 snapshots):")
        for i, snapshot in enumerate(snapshots[:5]):
            print(f"  Step {snapshot['step']:3d}: E = {snapshot['energy']:.6f}")
        if len(snapshots) > 10:
            print("  ...")
            for snapshot in snapshots[-5:]:
                print(f"  Step {snapshot['step']:3d}: E = {snapshot['energy']:.6f}")
        
    except Exception as e:
        print(f"❌ Error during snapshot generation: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True

if __name__ == "__main__":
    success = main()
    if success:
        print("\n🎉 Correlation snapshot generation completed successfully!")
    else:
        print("\n❌ Snapshot generation failed. Check the error messages above.")