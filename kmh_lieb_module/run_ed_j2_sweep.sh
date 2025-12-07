#!/bin/bash

# ED 에너지 추출 스크립트 - J2 스윕 (0.1 ~ 0.9, 0.05 간격)
# Usage: ./run_ed_j2_sweep.sh [lattice_size] [J1] [num_levels]
# Example: ./run_ed_j2_sweep.sh L=1 1.0 6

# 기본 파라미터 설정
LATTICE_SIZE=${1:-L=1}
J1=${2:-1.0}
NUM_LEVELS=${3:-6}

# 결과 저장 디렉토리 생성
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
RESULTS_DIR="results/ed_j2_sweep_${LATTICE_SIZE/=/}_${TIMESTAMP}"
mkdir -p "$RESULTS_DIR"

# 로그 파일 설정
LOG_FILE="$RESULTS_DIR/sweep.log"

echo "======================================================================" | tee "$LOG_FILE"
echo "ED Energy Extraction - J2 Sweep" | tee -a "$LOG_FILE"
echo "======================================================================" | tee -a "$LOG_FILE"
echo "Lattice Size: $LATTICE_SIZE" | tee -a "$LOG_FILE"
echo "J1: $J1" | tee -a "$LOG_FILE"
echo "Number of Levels: $NUM_LEVELS" | tee -a "$LOG_FILE"
echo "J2 Range: 0.1 to 0.9 (step: 0.05)" | tee -a "$LOG_FILE"
echo "Results Directory: $RESULTS_DIR" | tee -a "$LOG_FILE"
echo "======================================================================" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

# J2 값 배열 생성 (0.1부터 0.9까지 0.05 간격)
J2_VALUES=(0.10 0.15 0.20 0.25 0.30 0.35 0.40 0.45 0.50 0.55 0.60 0.65 0.70 0.75 0.80 0.85 0.90)

# 총 실행 횟수
TOTAL=${#J2_VALUES[@]}
CURRENT=0

# 각 J2 값에 대해 실행
for J2 in "${J2_VALUES[@]}"
do
    CURRENT=$((CURRENT + 1))
    echo "[$CURRENT/$TOTAL] Running ED for J2 = $J2..." | tee -a "$LOG_FILE"
    
    # 개별 결과 디렉토리 생성
    J2_DIR="$RESULTS_DIR/J2_${J2}"
    mkdir -p "$J2_DIR"
    
    # Python 스크립트 실행
    python 2-extract_ed_energies.py "$LATTICE_SIZE" "$J1" "$J2" "$NUM_LEVELS" > "$J2_DIR/output.txt" 2>&1
    
    # 실행 결과 확인
    if [ $? -eq 0 ]; then
        echo "  ✅ Success: J2 = $J2" | tee -a "$LOG_FILE"
    else
        echo "  ❌ Failed: J2 = $J2" | tee -a "$LOG_FILE"
    fi
    
    echo "" | tee -a "$LOG_FILE"
done

echo "======================================================================" | tee -a "$LOG_FILE"
echo "All calculations completed!" | tee -a "$LOG_FILE"
echo "Results saved in: $RESULTS_DIR" | tee -a "$LOG_FILE"
echo "======================================================================" | tee -a "$LOG_FILE"

# 모든 결과를 하나의 CSV 파일로 통합
echo "Combining results into summary file..." | tee -a "$LOG_FILE"
SUMMARY_FILE="$RESULTS_DIR/summary_all_j2.csv"

# CSV 헤더 작성
echo "J2,E0,E1,E2,E3,E4,E5,Gap_E1-E0,Gap_E2-E0" > "$SUMMARY_FILE"

# 각 J2 결과에서 에너지 추출
for J2 in "${J2_VALUES[@]}"
do
    J2_DIR="$RESULTS_DIR/J2_${J2}"
    OUTPUT_FILE="$J2_DIR/output.txt"
    
    if [ -f "$OUTPUT_FILE" ]; then
        # E0부터 E5까지 추출 (정규표현식 사용)
        E0=$(grep -oP "E0_exact = \K[-0-9.]+" "$OUTPUT_FILE" | head -1)
        E1=$(grep -oP "E1_exact = \K[-0-9.]+" "$OUTPUT_FILE" | head -1)
        E2=$(grep -oP "E2_exact = \K[-0-9.]+" "$OUTPUT_FILE" | head -1)
        E3=$(grep -oP "E3_exact = \K[-0-9.]+" "$OUTPUT_FILE" | head -1)
        E4=$(grep -oP "E4_exact = \K[-0-9.]+" "$OUTPUT_FILE" | head -1)
        E5=$(grep -oP "E5_exact = \K[-0-9.]+" "$OUTPUT_FILE" | head -1)
        
        # Gap 계산 (bc 사용)
        if [ -n "$E0" ] && [ -n "$E1" ]; then
            GAP1=$(echo "$E1 - $E0" | bc -l)
        else
            GAP1="N/A"
        fi
        
        if [ -n "$E0" ] && [ -n "$E2" ]; then
            GAP2=$(echo "$E2 - $E0" | bc -l)
        else
            GAP2="N/A"
        fi
        
        # CSV에 추가
        echo "$J2,$E0,$E1,$E2,$E3,$E4,$E5,$GAP1,$GAP2" >> "$SUMMARY_FILE"
    fi
done

echo "✅ Summary file created: $SUMMARY_FILE" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"
echo "Done!" | tee -a "$LOG_FILE"

