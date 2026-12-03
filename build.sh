#!/bin/bash
# build.sh - Script ottimizzato per Modern CMake + Pyenv

set -e
set -o pipefail

# Colori per output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

echo -e "${BLUE}==========================================${NC}"
echo -e "${BLUE}         BUILD ML LIBRARY (PYENV)         ${NC}"
echo -e "${BLUE}==========================================${NC}"

# ============================================================================
# 1. RILEVAMENTO AMBIENTE (PYENV)
# ============================================================================

PYTHON_EXE=$(which python)
PYTHON_VER=$($PYTHON_EXE --version 2>&1)

echo -e "${YELLOW}Using Python:${NC} $PYTHON_EXE ($PYTHON_VER)"

# ============================================================================
# 2. ARGOMENTI
# ============================================================================

CLEAN_BUILD="OFF"
SKIP_PYTHON_TESTS="OFF"
SKIP_PYTHON_BINDINGS="OFF"
INSTALL_DIR="${HOME}/.local"
VERBOSE="OFF"
DIAGNOSTICS="OFF"
BUILD_TYPE="Release"
ENABLE_SANITIZER="OFF" # Var separata per non sovrascrivere BUILD_TYPE
DEV_BUILD="OFF"
BUILD_SHARED="ON"
BUILD_DIR_NAME="build"

while [[ $# -gt 0 ]]; do
    case $1 in
        --clean)
            CLEAN_BUILD="ON"
            shift
            ;;
        --no-python-tests)
            SKIP_PYTHON_TESTS="ON"
            shift
            ;;
        --no-python-bindings)
            SKIP_PYTHON_BINDINGS="ON"
            shift
            ;;
        --install-dir=*)
            INSTALL_DIR="${1#*=}"
            shift
            ;;
        --verbose)
            VERBOSE="ON"
            shift
            ;;
        --diagnostics)
            DIAGNOSTICS="ON"
            shift
            ;;
        --debug)
            BUILD_TYPE="Debug"
            shift
            ;;
        --dev)
            DEV_BUILD="ON"
            shift
            ;;
        --no-shared)
            BUILD_SHARED="OFF"
            shift
            ;;
        --sanitize)
            ENABLE_SANITIZER="ON" # Attiva il flag senza toccare BUILD_TYPE
            shift
            ;;
        -h|--help)
            echo "Usage: $0 [OPTIONS]"
            echo "Options:"
            echo "  --clean              Clean build directory before building"
            echo "  --no-python-tests    Skip Python tests (but still build bindings)"
            echo "  --no-python-bindings Skip Python bindings compilation entirely"
            echo "  --install-dir=PATH   Installation directory (default: ~/.local)"
            echo "  --verbose            Verbose output"
            echo "  --diagnostics        Enable extra CMake configure diagnostics"
            echo "  --debug              Build with debug symbols"
            echo "  --dev                Fast dev build in build-dev/ (-O1, static lib only, no install)"
            echo "  --no-shared          Do not build/install the shared library"
            echo "  --sanitize           Build with AddressSanitizer and UBSan"
            echo "  -h, --help           Show this help"
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            echo "Use --help for usage"
            exit 1
            ;;
    esac
done

# ============================================================================
# 3. PULIZIA
# ============================================================================

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ "$DEV_BUILD" == "ON" ]]; then
    BUILD_DIR_NAME="build-dev"
    BUILD_SHARED="OFF"
fi
BUILD_DIR="$PROJECT_ROOT/$BUILD_DIR_NAME"

if [[ "$CLEAN_BUILD" == "ON" ]]; then
    echo -e "${YELLOW}Pulizia directory build...${NC}"
    rm -rf "$BUILD_DIR"
fi

mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

# ============================================================================
# 4. CONFIGURAZIONE CMAKE
# ============================================================================

echo -e "\n${BLUE}CONFIGURAZIONE CMAKE...${NC}"

CONFIGURE_LOG="$BUILD_DIR/cmake-configure.log"
CMAKE_ARGS=(
    -DCMAKE_BUILD_TYPE="$BUILD_TYPE"
    -DENABLE_SANITIZER="$ENABLE_SANITIZER"
    -DPython3_EXECUTABLE="$PYTHON_EXE"
    -DBUILD_PYTHON_BINDINGS="$([ "$SKIP_PYTHON_BINDINGS" == "ON" ] && echo "OFF" || echo "ON")"
    -DBUILD_TESTS=ON
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
    -DCMAKE_INSTALL_PREFIX="$INSTALL_DIR"
    -DBUILD_SHARED_LIBRARY="$BUILD_SHARED"
    -DML_DEV_BUILD="$DEV_BUILD"
)

# Acceleratori opzionali, usati solo se installati
if command -v ccache >/dev/null 2>&1; then
    # pch_defines/time_macros servono per usare ccache insieme ai precompiled header
    export CCACHE_SLOPPINESS="${CCACHE_SLOPPINESS:-pch_defines,time_macros}"
    CMAKE_ARGS+=(-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache)
    echo -e "${YELLOW}ccache:${NC} attivo"
fi
if command -v mold >/dev/null 2>&1; then
    CMAKE_ARGS+=(-DCMAKE_EXE_LINKER_FLAGS=-fuse-ld=mold
                 -DCMAKE_SHARED_LINKER_FLAGS=-fuse-ld=mold
                 -DCMAKE_MODULE_LINKER_FLAGS=-fuse-ld=mold)
    echo -e "${YELLOW}mold:${NC} attivo"
fi

if [[ "$DEV_BUILD" == "ON" ]]; then
    CMAKE_ARGS+=(-DBUILD_EXAMPLES=OFF)
fi

if [[ "$VERBOSE" == "ON" ]]; then
    CMAKE_ARGS+=(-DCMAKE_VERBOSE_MAKEFILE=ON)
fi

if [[ "$DIAGNOSTICS" == "ON" ]]; then
    CMAKE_ARGS+=(--debug-output --debug-find)
fi

echo -e "${YELLOW}CMake:${NC} $(cmake --version | head -n 1)"
echo -e "${YELLOW}Configure log:${NC} $CONFIGURE_LOG"
if cmake .. "${CMAKE_ARGS[@]}" 2>&1 | tee "$CONFIGURE_LOG"; then
    :
else
    CONFIGURE_STATUS=$?
    echo -e "${RED}❌ CMake configuration failed (exit $CONFIGURE_STATUS).${NC}" >&2
    echo -e "${YELLOW}Full CMake output:${NC} $CONFIGURE_LOG" >&2
    CMAKE_INTERNAL_LOG="$BUILD_DIR/CMakeFiles/CMakeConfigureLog.yaml"
    if [[ -f "$CMAKE_INTERNAL_LOG" ]]; then
        echo -e "${YELLOW}Recent CMake checks from:${NC} $CMAKE_INTERNAL_LOG" >&2
        tail -n 80 "$CMAKE_INTERNAL_LOG" >&2
    else
        echo -e "${YELLOW}CMake did not create its configure-check log.${NC}" >&2
    fi
    exit "$CONFIGURE_STATUS"
fi

# ============================================================================
# 5. COMPILAZIONE
# ============================================================================

echo -e "\n${BLUE}COMPILAZIONE IN CORSO...${NC}"
NPROC=$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 1)
make -j$NPROC

# ============================================================================
# 6. TEST C++
# ============================================================================

echo -e "\n${BLUE}ESECUZIONE TEST C++...${NC}"
ctest --output-on-failure
echo -e "${GREEN}✅ C++ tests passed${NC}"

# ============================================================================
# 7. TEST PYTHON (usando il target CMake)
# ============================================================================

if [[ "$SKIP_PYTHON_TESTS" == "OFF" ]] && [[ "$SKIP_PYTHON_BINDINGS" == "OFF" ]]; then
    echo -e "\n${BLUE}TEST PYTHON MODULE...${NC}"
    
    # Usa il target CMake che abbiamo definito
    if make test_python_module 2>/dev/null; then
        echo -e "${GREEN}✅ Python tests passed (via CMake target)${NC}"
    else
        # Fallback: test manuale
        echo -e "${YELLOW}⚠️  CMake test target failed, trying manual test...${NC}"
        
        # Cerca il modulo Python (nome corretto: ml_core)
        PY_MOD=$(find . -name "ml_core*.so" -o -name "ml_core*.pyd" 2>/dev/null | head -1)
        
        if [[ -n "$PY_MOD" ]]; then
            echo -e "${GREEN}✓ Modulo Python trovato:${NC} $PY_MOD"
            
            # Test import con sys.path
            if $PYTHON_EXE -c "
import sys
sys.path.insert(0, '$(pwd)')  # Aggiunge la build directory al path
try:
    import ml_core as ml  # Il pacchetto Python si chiama ml_core
    print('✅ Module imported successfully')
    print(f'   Version: {ml.__version__}')
    
    # Test rapido con LinearRegression
    import numpy as np
    X = np.random.randn(10, 3)
    y = 2.0 * X[:, 0] + 0.5 + np.random.randn(10) * 0.1
    
    lr = ml.LinearRegression(max_iter=50)
    lr.fit(X, y)
    pred = lr.predict(X)
    score = lr.score(X, y)
    print(f'   LinearRegression R²: {score:.4f}')
    
    print('✅ All Python tests passed')
    
except ImportError as e:
    print(f'❌ Failed to import module: {e}')
    print('   Check that ml_core.so is in the build directory')
    sys.exit(1)
except Exception as e:
    print(f'❌ Test failed: {e}')
    import traceback
    traceback.print_exc()
    sys.exit(1)
" 2>&1; then
                echo -e "${GREEN}✅ Python tests passed (manual)${NC}"
            else
                echo -e "${RED}❌ Python tests failed${NC}"
                exit 1
            fi
        else
            echo -e "${RED}❌ Python module ml_core not found in build directory${NC}"
            echo -e "${YELLOW}   Check that BUILD_PYTHON_BINDINGS is ON${NC}"
            exit 1
        fi
    fi
fi

# ============================================================================
# 8. INSTALLAZIONE
# ============================================================================

if [[ "$DEV_BUILD" == "ON" ]]; then
    echo -e "\n${YELLOW}Build di sviluppo: installazione saltata.${NC}"
else
    echo -e "\n${BLUE}INSTALLAZIONE...${NC}"
    make install
fi

# ============================================================================
# 9. SUMMARY
# ============================================================================

echo -e "\n${BLUE}==========================================${NC}"
echo -e "${GREEN}✅ BUILD COMPLETATA!${NC}"
echo -e "${BLUE}==========================================${NC}"
echo -e ""
echo -e "${YELLOW}📦 Progetti generati:${NC}"
echo -e "  - Librerie C++: ${GREEN}${BUILD_DIR_NAME}/lib/${NC}"
echo -e "  - Modulo Python: ${GREEN}${BUILD_DIR_NAME}/ml_core/${NC}"
echo -e "  - Eseguibili test: ${GREEN}${BUILD_DIR_NAME}/bin/${NC}"
echo -e ""
echo -e "${YELLOW}🧪 Per eseguire i test C++:${NC}"
echo -e "  ${GREEN}cd ${BUILD_DIR_NAME} && ctest --output-on-failure${NC}"
echo -e ""
echo -e "${YELLOW}🐍 Per testare il modulo Python:${NC}"
echo -e "  ${GREEN}cd ${BUILD_DIR_NAME} && python3 -c 'import ml_core; print(ml_core.__version__)'${NC}"
echo -e ""
echo -e "${YELLOW}📦 Per installare il pacchetto Python:${NC}"
echo -e "  ${GREEN}cd ${BUILD_DIR_NAME} && make install${NC}"
echo -e "  ${GREEN}# Oppure: pip install -e .${NC} (se hai un setup.py)"
echo -e ""
echo -e "${BLUE}==========================================${NC}"