#!/bin/bash

# ============================================================================
# Pickle to CSV 일괄 변환 스크립트
# ed_vqd_L1_J2=0.5_s=0_reps={number} 폴더 안의 e{number}_state.pkl 파일들을
# 4-analyze-pkl-to-csv.py 스크립트로 변환합니다.
# ============================================================================

# 색상 정의
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# 스크립트 경로 설정
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_SCRIPT="${SCRIPT_DIR}/kmh_lieb_module/4-analyze-pkl-to-csv.py"
RESULTS_DIR="${SCRIPT_DIR}/kmh_lieb_module/results"

# 스크립트 존재 확인
if [ ! -f "$PYTHON_SCRIPT" ]; then
    echo -e "${RED}❌ Error: Python script not found at ${PYTHON_SCRIPT}${NC}"
    exit 1
fi

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}  Pickle to CSV 일괄 변환${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""
echo -e "Python Script: ${PYTHON_SCRIPT}"
echo -e "Results Dir:   ${RESULTS_DIR}"
echo ""

# 카운터 초기화
total_files=0
success_files=0
failed_files=0

# ed_vqd_L1_J2=0.5_s=0_reps=* 패턴의 폴더 찾기
echo -e "${YELLOW}🔍 Searching for directories matching pattern: ed_vqd_L1_J2=0.5_s=0_reps=*${NC}"
echo ""

for dir in "${RESULTS_DIR}"/ed_vqd_L1_J2=0.5_s=0_reps=*; do
    # 디렉토리가 실제로 존재하는지 확인
    if [ ! -d "$dir" ]; then
        continue
    fi

    dir_name=$(basename "$dir")
    echo -e "${GREEN}📁 Processing directory: ${dir_name}${NC}"

    # 해당 디렉토리 내의 e*_state.pkl 파일 찾기
    found_files=false
    for pkl_file in "$dir"/e*_state.pkl; do
        # 파일이 실제로 존재하는지 확인
        if [ ! -f "$pkl_file" ]; then
            continue
        fi

        found_files=true
        file_name=$(basename "$pkl_file")
        total_files=$((total_files + 1))

        echo -e "   ${BLUE}→${NC} Processing: ${file_name}"

        # Python 스크립트 실행 (명령줄 인자로 파일 경로 전달)
        python3 "$PYTHON_SCRIPT" "$pkl_file"

        # 실행 결과 확인
        if [ $? -eq 0 ]; then
            success_files=$((success_files + 1))
            echo -e "   ${GREEN}✓${NC} Success"
        else
            failed_files=$((failed_files + 1))
            echo -e "   ${RED}✗${NC} Failed"
        fi
        echo ""
    done

    if [ "$found_files" = false ]; then
        echo -e "   ${YELLOW}⚠${NC}  No e*_state.pkl files found in this directory"
        echo ""
    fi
done

# 결과 요약
echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}  변환 완료${NC}"
echo -e "${BLUE}========================================${NC}"
echo -e "Total files:   ${total_files}"
echo -e "${GREEN}Success:       ${success_files}${NC}"
if [ $failed_files -gt 0 ]; then
    echo -e "${RED}Failed:        ${failed_files}${NC}"
else
    echo -e "Failed:        ${failed_files}"
fi
echo -e "${BLUE}========================================${NC}"

# 종료 코드 반환
if [ $failed_files -gt 0 ]; then
    exit 1
else
    exit 0
fi

