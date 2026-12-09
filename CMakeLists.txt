cmake_minimum_required(VERSION 3.15)
project(ML_Library VERSION 4.5.0 LANGUAGES CXX)

# ============================================================================
# OPZIONI DI CONFIGURAZIONE
# ============================================================================
option(BUILD_PYTHON_BINDINGS "Costruisci i binding Python" ON)
option(BUILD_TESTS "Costruisci i test C++" ON)
option(BUILD_BENCHMARKS "Costruisci i benchmark di performance" OFF)
option(BUILD_EXAMPLES "Costruisci esempi" ON)
option(USE_OPENMP "Usa OpenMP per parallelizzazione" OFF)
option(USE_PCH "Usa i precompiled header (Eigen, GTest, pybind11) per velocizzare la build" ON)
option(BUILD_SHARED_LIBRARY "Compila e installa anche ml_library_shared (raddoppia la compilazione della libreria)" ON)
option(ML_DEV_BUILD "Build di sviluppo veloce: -O1, niente libreria condivisa, binding senza LTO/strip" OFF)
option(VERBOSE_OUTPUT "Output verboso di configurazione" ON)
option(BUILD_SHARED_LIBS "Build shared libraries instead of static" OFF)
option(ENABLE_SANITIZER "Abilita AddressSanitizer e UndefinedBehaviorSanitizer" OFF)

# ============================================================================
# IMPOSTAZIONI GLOBALI
# ============================================================================
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Directory di output
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

if(ML_DEV_BUILD)
    set(BUILD_SHARED_LIBRARY OFF)
    set(CMAKE_CXX_FLAGS_RELEASE "-O1 -DNDEBUG")
endif()
# Con BUILD_SHARED_LIBS la condivisa è il target predefinito e serve comunque
if(BUILD_SHARED_LIBS)
    set(BUILD_SHARED_LIBRARY ON)
endif()

# I precompiled header richiedono CMake >= 3.16
if(USE_PCH AND CMAKE_VERSION VERSION_LESS 3.16)
    message(STATUS "⚠️  CMake < 3.16: precompiled header disabilitati")
    set(USE_PCH OFF)
endif()

# ============================================================================
# CONFIGURAZIONE SANITIZERS (ASan + UBSan)
# ============================================================================
if(ENABLE_SANITIZER)
    if(VERBOSE_OUTPUT)
        message(STATUS "🛡️ Enabling AddressSanitizer and UndefinedBehaviorSanitizer...")
    endif()
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined)
endif()

# ============================================================================
# RICERCA DIPENDENZE
# ============================================================================
if(VERBOSE_OUTPUT)
    message(STATUS "========================================")
    message(STATUS "🔍 Ricerca dipendenze...")
endif()

# 1. Python3 e pybind11 servono solo per i binding
if(BUILD_PYTHON_BINDINGS)
    find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
    if(VERBOSE_OUTPUT)
        message(STATUS "✅ Python trovato: ${Python3_EXECUTABLE}")
        message(STATUS "   Version: ${Python3_VERSION}")

        # Info pyenv se presente
        if(DEFINED ENV{PYENV_ROOT})
            message(STATUS "   Pyenv: $ENV{PYENV_ROOT}")
        endif()
    endif()
endif()

# 2. Eigen3
find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(Threads REQUIRED)
if(VERBOSE_OUTPUT)
    message(STATUS "✅ Eigen3 trovato: ${EIGEN3_VERSION}")
endif()

# 3. pybind11
if(BUILD_PYTHON_BINDINGS)
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -c "import pybind11; print(pybind11.get_cmake_dir())"
        OUTPUT_VARIABLE pybind11_CMAKE_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )

    if(pybind11_CMAKE_DIR)
        if(VERBOSE_OUTPUT)
            message(STATUS "🐍 Percorso CMake pybind11 trovato: ${pybind11_CMAKE_DIR}")
        endif()
        list(APPEND CMAKE_PREFIX_PATH "${pybind11_CMAKE_DIR}")
        find_package(pybind11 CONFIG REQUIRED)
    else()
        if(VERBOSE_OUTPUT)
            message(STATUS "📦 pybind11 non trovato tramite modulo Python, scaricando...")
        endif()
        include(FetchContent)
        FetchContent_Declare(
            pybind11
            GIT_REPOSITORY https://github.com/pybind/pybind11.git
            GIT_TAG v2.13.1
        )
        FetchContent_MakeAvailable(pybind11)
    endif()
endif()

# 5. CONFIGURAZIONE TEST (GTest)
if(BUILD_TESTS)
    if(VERBOSE_OUTPUT)
        message(STATUS "🧪 Configurazione Google Test...")
    endif()

    find_package(GTest QUIET)

    if(NOT GTEST_FOUND)
        if(VERBOSE_OUTPUT)
            message(STATUS "📦 GTest non trovato nel sistema, scaricamento tramite FetchContent...")
        endif()
        include(FetchContent)
        FetchContent_Declare(
          ggoogletest
          URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.tar.gz
        )
        set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
        FetchContent_MakeAvailable(googletest)
    else()
        if(VERBOSE_OUTPUT)
            message(STATUS "✅ GTest trovato nel sistema")
        endif()
    endif()
endif()

# 6. OpenMP opzionale
if(USE_OPENMP)
    find_package(OpenMP)
    if(OpenMP_FOUND)
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
        if(VERBOSE_OUTPUT)
            message(STATUS "✅ OpenMP abilitato")
        endif()
    else()
        message(WARNING "⚠️  OpenMP non trovato")
    endif()
endif()

# ============================================================================
# SOTTODIRECTORY
# ============================================================================
if(VERBOSE_OUTPUT)
    message(STATUS "========================================")
    message(STATUS "🏗️  Configurazione sottodirectory...")
endif()

# Libreria principale
add_subdirectory(src)

# Python bindings
if(BUILD_PYTHON_BINDINGS)
    if(VERBOSE_OUTPUT)
        message(STATUS "🐍 Building Python bindings...")
    endif()
    add_subdirectory(pybinding)
endif()

# Test
if(BUILD_TESTS)
    if(VERBOSE_OUTPUT)
        message(STATUS "🧪 Building tests...")
    endif()
    enable_testing()
    add_subdirectory(tests)
endif()

if(BUILD_BENCHMARKS)
    enable_testing()
    add_subdirectory(tests/performance)
endif()

# Esempi
if(BUILD_EXAMPLES)
    if(VERBOSE_OUTPUT)
        message(STATUS "📚 Building examples...")
    endif()
    add_subdirectory(examples)
endif()

# ============================================================================
# INSTALLAZIONE
# ============================================================================
install(DIRECTORY include/ DESTINATION include
    FILES_MATCHING PATTERN "*.h"
)
install(FILES LICENSE THIRD_PARTY_NOTICES.md
    DESTINATION share/licenses/ml_core
)
install(DIRECTORY licenses/
    DESTINATION share/licenses/ml_core/third-party
)

# ============================================================================
# RIEPILOGO FINALE
# ============================================================================
if(VERBOSE_OUTPUT)
    message(STATUS "")
    message(STATUS "========================================")
    message(STATUS "✅ Configuration Complete")
    message(STATUS "========================================")
    message(STATUS "Project:      ML Library v${PROJECT_VERSION}")
    message(STATUS "Build type:   ${CMAKE_BUILD_TYPE}")
    message(STATUS "Sanitizers:   ${ENABLE_SANITIZER}")
    message(STATUS "")
    message(STATUS "Features:")
    message(STATUS "  Python bindings: ${BUILD_PYTHON_BINDINGS}")
    message(STATUS "  Tests:           ${BUILD_TESTS}")
    message(STATUS "  Examples:        ${BUILD_EXAMPLES}")
    message(STATUS "  OpenMP:          ${USE_OPENMP}")
    message(STATUS "  PCH:             ${USE_PCH}")
    message(STATUS "  Dev build:       ${ML_DEV_BUILD}")
    message(STATUS "  Shared library:  ${BUILD_SHARED_LIBRARY}")
    message(STATUS "  Shared libs:     ${BUILD_SHARED_LIBS}")
    message(STATUS "")
    message(STATUS "Dependencies:")
    message(STATUS "  Python:          ${Python3_VERSION}")
    message(STATUS "  Eigen3:          ${EIGEN3_VERSION}")
    message(STATUS "  pybind11:        ${pybind11_VERSION}")
    message(STATUS "")
    message(STATUS "Next commands:")
    message(STATUS "  make -j\$(nproc)")
    if(BUILD_PYTHON_BINDINGS)
        message(STATUS "  make test_python_module")
    endif()
    if(BUILD_TESTS)
        message(STATUS "  ctest --output-on-failure")
    endif()
    message(STATUS "  make install")
    message(STATUS "========================================")
endif()