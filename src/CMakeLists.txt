# ============================================================================
# CONFIGURAZIONE SORGENTI ML LIBRARY
# ============================================================================
message(STATUS "📦 Configuring ML Library sources...")

# ============================================================================
# 1. ELENCO COMPLETO DEI SORGENTI
# ============================================================================
set(ML_LIBRARY_SOURCES
    # Models
    models/estimator.cpp
    models/linear_regression.cpp
    models/logistic_regression.cpp
    models/decision_tree_classifier.cpp
    models/decision_tree_regressor.cpp
    models/gradient_boosting_regressor.cpp
    models/gradient_boosting_classifier.cpp
    models/random_forest_classifier.cpp
    models/random_forest_regressor.cpp
    models/isolation_forest.cpp
    models/neural_network.cpp
    
    # Layers
    components/layers/layer_factory.cpp  
    components/layers/layer_registry.cpp    
    components/layers/dense_layer.cpp
    components/layers/pooling_layer.cpp  
    components/layers/recurrent_layer.cpp
    components/layers/simple_rnn_layer.cpp    
    components/layers/lstm_layer.cpp          
    components/layers/gru_layer.cpp
    components/layers/batch_norm_layer.cpp
    components/layers/conv2d_layer.cpp
    components/layers/dropout_layer.cpp
    components/layers/flatten_layer.cpp     
    
    # Loss
    components/loss/binary_cross_entropy_loss.cpp
    components/loss/categorical_cross_entropy_loss.cpp
    components/loss/huber_loss.cpp
    components/loss/loss_factory.cpp
    components/loss/mean_absolute_error_loss.cpp
    components/loss/mean_squared_error_loss.cpp



    
    
    # Activation
    components/activation/activation.cpp
    
    # Optimizers
    components/optimizers/sgd_optimizer.cpp
    components/optimizers/adam_optimizer.cpp
    components/optimizers/momentum_optimizer.cpp
    components/optimizers/rmsprop_optimizer.cpp
    components/optimizers/adagrad_optimizer.cpp
    components/optimizers/optimizer.cpp

    # Regularizers
    components/regularizers/regularizer.cpp
    components/regularizers/l1_regularizer.cpp
    components/regularizers/l2_regularizer.cpp
    components/regularizers/elastic_net_regularizer.cpp

    ## Serialization
    #serialization/model_serializer.cpp
)

# Informazioni
list(LENGTH ML_LIBRARY_SOURCES NUM_SOURCES)
message(STATUS "  Total source files: ${NUM_SOURCES}")

# ============================================================================
# 2. INCLUDES
# ============================================================================
set(PUBLIC_INCLUDE_DIRS
    ${CMAKE_SOURCE_DIR}/include
    ${EIGEN3_INCLUDE_DIRS}
)

set(PRIVATE_INCLUDE_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_SOURCE_DIR}/include/exceptions
    ${CMAKE_SOURCE_DIR}/
)

# ============================================================================
# 3. LIBRERIA STATICA
# ============================================================================
add_library(ml_library_static STATIC ${ML_LIBRARY_SOURCES})

target_include_directories(ml_library_static
    PUBLIC ${PUBLIC_INCLUDE_DIRS}
    PRIVATE ${PRIVATE_INCLUDE_DIRS}
)

target_link_libraries(ml_library_static PUBLIC Eigen3::Eigen Threads::Threads)
target_compile_definitions(ml_library_static PUBLIC EIGEN_MPL2_ONLY)

# ============================================================================
# 4. LIBRERIA DINAMICA
# ============================================================================
# Se non richiesta resta definita ma fuori da "all": si compila solo su richiesta
if(BUILD_SHARED_LIBRARY)
    add_library(ml_library_shared SHARED ${ML_LIBRARY_SOURCES})
else()
    add_library(ml_library_shared SHARED EXCLUDE_FROM_ALL ${ML_LIBRARY_SOURCES})
endif()

target_include_directories(ml_library_shared
    PUBLIC ${PUBLIC_INCLUDE_DIRS}
    PRIVATE ${PRIVATE_INCLUDE_DIRS}
)

target_link_libraries(ml_library_shared PUBLIC Eigen3::Eigen Threads::Threads)
target_compile_definitions(ml_library_shared PUBLIC EIGEN_MPL2_ONLY)

# Export symbols
target_compile_definitions(ml_library_shared PRIVATE ML_LIBRARY_EXPORT)

# ============================================================================
# 5. PROPRIETÀ COMUNI
# ============================================================================
# Nomi uniformi
set_target_properties(ml_library_static PROPERTIES
    OUTPUT_NAME "ml_library"
    ARCHIVE_OUTPUT_NAME "ml_library"
)

set_target_properties(ml_library_shared PROPERTIES
    OUTPUT_NAME "ml_library"
    ARCHIVE_OUTPUT_NAME "ml_library"
    LIBRARY_OUTPUT_NAME "ml_library"
    POSITION_INDEPENDENT_CODE ON
)

# Flag di compilazione
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    # Flag comuni
    set(COMMON_FLAGS
        -Wall
        -Wextra
        -Wpedantic
        -Wshadow
        -Wno-unused-parameter
    )
    
    target_compile_options(ml_library_static PRIVATE ${COMMON_FLAGS})
    target_compile_options(ml_library_shared PRIVATE ${COMMON_FLAGS})
    
    # Specifico per shared
    target_compile_options(ml_library_shared PRIVATE
        -fvisibility=hidden
        -fvisibility-inlines-hidden
    )
    
    # Debug vs Release
    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
        target_compile_options(ml_library_static PRIVATE -O0 -g -DDEBUG)
        target_compile_options(ml_library_shared PRIVATE -O0 -g -DDEBUG)
    else()
        if(ML_DEV_BUILD)
            set(ML_OPT_LEVEL -O1)
        else()
            set(ML_OPT_LEVEL -O3)
        endif()
        target_compile_options(ml_library_static PRIVATE ${ML_OPT_LEVEL} -DNDEBUG)
        target_compile_options(ml_library_shared PRIVATE ${ML_OPT_LEVEL} -DNDEBUG)
    endif()
endif()

# Eigen/Dense è incluso da quasi tutti i sorgenti: lo si precompila una volta
# per target (statica e condivisa hanno flag diversi e non possono condividerlo)
if(USE_PCH)
    target_precompile_headers(ml_library_static PRIVATE <Eigen/Dense>)
    target_precompile_headers(ml_library_shared PRIVATE <Eigen/Dense>)
endif()

# ============================================================================
# 6. ALIAS (VERSIONE SICURA)
# ============================================================================
# MODIFICA: Usa nomi senza namespace se CMake < 3.11
# Oppure controlla la versione di CMake

# Controlla versione CMake per namespace support
if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.11)
    # Namespace supportato
    add_library(ML::Static ALIAS ml_library_static)
    add_library(ML::Shared ALIAS ml_library_shared)
    
    # Target unificato (usa BUILD_SHARED_LIBS)
    if(BUILD_SHARED_LIBS)
        add_library(ml_library ALIAS ml_library_shared)
        add_library(ML::Library ALIAS ml_library_shared)
        message(STATUS "  Default: Shared library (.so/.dll)")
    else()
        add_library(ml_library ALIAS ml_library_static)
        add_library(ML::Library ALIAS ml_library_static)
        message(STATUS "  Default: Static library (.a/.lib)")
    endif()
else()
    # Fallback senza namespace
    message(STATUS "  ⚠️  CMake < 3.11, using simple aliases")
    add_library(ml_library_static_alias ALIAS ml_library_static)
    add_library(ml_library_shared_alias ALIAS ml_library_shared)
    
    # Target unificato
    if(BUILD_SHARED_LIBS)
        add_library(ml_library ALIAS ml_library_shared)
        message(STATUS "  Default: Shared library (.so/.dll)")
    else()
        add_library(ml_library ALIAS ml_library_static)
        message(STATUS "  Default: Static library (.a/.lib)")
    endif()
endif()

# ============================================================================
# 7. INSTALLAZIONE
# ============================================================================
set(ML_INSTALL_TARGETS ml_library_static)
if(BUILD_SHARED_LIBRARY)
    list(APPEND ML_INSTALL_TARGETS ml_library_shared)
endif()
install(TARGETS ${ML_INSTALL_TARGETS}
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
)

# ============================================================================
# 8. CONFIGURAZIONE COMPLETATA
# ============================================================================
message(STATUS "✅ ML Library sources configured")
message(STATUS "  Available targets:")
message(STATUS "    - ml_library_static (static)")
message(STATUS "    - ml_library_shared (shared)")
message(STATUS "    - ml_library (alias, uses BUILD_SHARED_LIBS)")
message(STATUS "    - ML::Library (recommended alias)")