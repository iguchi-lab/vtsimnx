cmake_minimum_required(VERSION 3.13)
project(vtsimnx_solver)

# C++17標準を要求
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# インクルードディレクトリ
include_directories(${CMAKE_SOURCE_DIR})
include_directories(${CMAKE_SOURCE_DIR}/nlohmann)
include_directories(${CMAKE_SOURCE_DIR}/utils)
include_directories(${CMAKE_SOURCE_DIR}/../archenv/include)
include_directories(${CMAKE_SOURCE_DIR}/../archenv)
include_directories(${CMAKE_SOURCE_DIR}/..)

# ソースファイルの定義
set(PARSER_SOURCES
    parser/sim_constants_parser.cpp
    parser/nodes_parser.cpp
    parser/branches_parser.cpp
    parser/input_series.cpp
)

set(NETWORK_SOURCES
    network/contaminant_network.cpp
    network/contaminant_network_outputs.cpp
    network/ventilation_network.cpp
    network/ventilation_network_outputs.cpp
    network/thermal_network.cpp
    network/thermal_network_outputs.cpp
    network/humidity_network.cpp
    network/humidity_network_outputs.cpp
)

set(VENTILATION_PRESSURE_SOURCES
    core/ventilation/pressure_solver.cpp
    core/ventilation/pressure_flow_eval.cpp
    core/ventilation/pressure_solver_orchestrate.cpp
    core/ventilation/pressure_solver_mixed_opening.cpp
    core/ventilation/pressure_solver_warmstart.cpp
    core/ventilation/pressure_search.cpp
    core/ventilation/pressure_newton.cpp
    core/ventilation/pressure_mixed_passive.cpp
    core/ventilation/pressure_mixed_passive_network.cpp
    core/ventilation/pressure_coordinate_fan.cpp
    core/ventilation/pressure_solver_fallback.cpp
    core/ventilation/pressure_solver_fallback_partition.cpp
    core/ventilation/pressure_solver_fallback_aggregate.cpp
    core/ventilation/pressure_solver_fallback_mutation.cpp
    core/ventilation/pressure_solver_fallback_full.cpp
    core/ventilation/pressure_solver_fallback_decision.cpp
    core/ventilation/wind_pressure_continuation.cpp
)

set(CORE_SOURCES
    ${VENTILATION_PRESSURE_SOURCES}
    core/thermal/thermal_solver.cpp
    core/thermal/thermal_solver_linear_direct.cpp
    core/thermal/thermal_direct_internal.cpp
    core/thermal/thermal_direct_topology.cpp
    core/thermal/thermal_direct_rhs.cpp
    core/thermal/thermal_direct_build.cpp
    core/thermal/thermal_direct_solve.cpp
    core/thermal/thermal_sparse_lu_backend.cpp
    core/thermal/thermal_direct_postprocess.cpp
    core/humidity/humidity_coupling.cpp
    core/humidity/humidity_solver.cpp
)

set(AIRCON_SOURCES
    aircon/aircon_controller.cpp
    aircon/aircon_controller_acceptance.cpp
    aircon/aircon_controller_capacity.cpp
    aircon/aircon_controller_duct_airflow.cpp
    aircon/aircon_controller_humidity_search.cpp
    aircon/aircon_controller_onoff_apply.cpp
    aircon/aircon_operating_point.cpp
    aircon/aircon_power.cpp
    aircon/aircon_onoff.cpp
    aircon/aircon_latent.cpp
    aircon/aircon_capacity.cpp
    aircon/aircon_airflow.cpp
    aircon/aircon_network_utils.cpp
    hrv/hrv_controller.cpp
)

set(ACMODEL_SOURCES
    ../acmodel/acmodel.cpp
    ../acmodel/aircon_constants.cpp
    ../acmodel/aircon_spec.cpp
    ../acmodel/refrigerant_calculator.cpp
    ../acmodel/criepi_model.cpp
    ../acmodel/rac_model.cpp
    ../acmodel/duct_central_model.cpp
    ../acmodel/latent_evaluate_model.cpp
)

set(ARCHENV_SOURCES
    ../archenv/archenv_core.cpp
    ../archenv/archenv_pmv.cpp
    ../archenv/archenv_jis.cpp
    ../archenv/archenv_fungal.cpp
)

set(MAIN_SOURCES
    simulation_runner.cpp
    simulation_runner_helpers.cpp
    simulation_coupled_step.cpp
    simulation_coupling_control.cpp
    simulation_timestep_result.cpp
    simulation_timestep_state.cpp
    simulation_aircon_iteration.cpp
    simulation_inner_coupling.cpp
    core/dry_coupling.cpp
    core/dry_coupling_policy.cpp
    transport/concentration_solver.cpp
    transport/concentration_exponential.cpp
    app/vtsimnx_app.cpp
    output/artifact_io.cpp
)

# すべてのソースファイル
set(ALL_SOURCES
    ${PARSER_SOURCES}
    ${NETWORK_SOURCES}
    ${CORE_SOURCES}
    ${AIRCON_SOURCES}
    ${ACMODEL_SOURCES}
    ${ARCHENV_SOURCES}
    ${MAIN_SOURCES}
)

# Compile numerical code once, and share it with the CLI and every C++ test.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/../build)
find_package(Boost REQUIRED)
find_package(Eigen3 REQUIRED)
option(VTSIMNX_ENABLE_KLU "Enable KLU backend for thermal direct solver" ON)
option(VTSIMNX_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(VTSIMNX_ENABLE_COVERAGE "Enable GCC/Clang --coverage instrumentation" OFF)
option(VTSIMNX_BUILD_CPP_TESTS "Build C++ unit tests for solver" ON)

add_library(vtsimnx_core STATIC ${ALL_SOURCES})
# Generate only one small header; unchanged metadata does not trigger rebuilds.
add_custom_target(vtsimnx_build_info
    COMMAND ${CMAKE_COMMAND}
        "-DROOT=${CMAKE_CURRENT_SOURCE_DIR}/../.."
        "-DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/solver_build_info.h"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/write_build_info.cmake"
    BYPRODUCTS "${CMAKE_CURRENT_BINARY_DIR}/solver_build_info.h"
    VERBATIM)
add_dependencies(vtsimnx_core vtsimnx_build_info)
target_include_directories(vtsimnx_core PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")

target_link_libraries(vtsimnx_core PUBLIC Boost::boost Eigen3::Eigen)
target_compile_options(vtsimnx_core PRIVATE -Wall -Wextra)
if(VTSIMNX_ENABLE_KLU)
    find_path(KLU_INCLUDE_DIR NAMES klu.h PATH_SUFFIXES suitesparse)
    find_library(KLU_LIBRARY NAMES klu)
    if(KLU_INCLUDE_DIR AND KLU_LIBRARY)
        target_include_directories(vtsimnx_core PUBLIC ${KLU_INCLUDE_DIR})
        target_compile_definitions(vtsimnx_core PUBLIC VTSIMNX_USE_KLU=1)
        target_link_libraries(vtsimnx_core PUBLIC ${KLU_LIBRARY})
        foreach(dependency suitesparseconfig amd colamd btf)
            find_library(${dependency}_LIBRARY NAMES ${dependency})
            if(${dependency}_LIBRARY)
                target_link_libraries(vtsimnx_core PUBLIC ${${dependency}_LIBRARY})
            endif()
        endforeach()
    else()
        message(STATUS "KLU not found; using Eigen::SparseLU")
    endif()
endif()
if(VTSIMNX_ENABLE_SANITIZERS)
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        message(FATAL_ERROR "Sanitizers require GCC or Clang")
    endif()
    target_compile_options(vtsimnx_core PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(vtsimnx_core PUBLIC -fsanitize=address,undefined)
endif()
if(VTSIMNX_ENABLE_COVERAGE)
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        message(FATAL_ERROR "Coverage requires GCC or Clang")
    endif()
    if(VTSIMNX_ENABLE_SANITIZERS)
        message(FATAL_ERROR "VTSIMNX_ENABLE_COVERAGE and VTSIMNX_ENABLE_SANITIZERS are mutually exclusive")
    endif()
    target_compile_options(vtsimnx_core PUBLIC --coverage -O0 -g)
    target_link_options(vtsimnx_core PUBLIC --coverage)
endif()
add_executable(vtsimnx_solver vtsimnx_solver.cpp)
target_link_libraries(vtsimnx_solver PRIVATE vtsimnx_core)

if(VTSIMNX_BUILD_CPP_TESTS)
    enable_testing()
    # Verify the Newton/LM implementation without linking Ceres or the core.
    add_executable(vtsimnx_solver_cpp_test_pressure_newton_standalone
        tests_cpp/test_pressure_newton_standalone.cpp
        core/ventilation/pressure_newton.cpp)
    target_link_libraries(vtsimnx_solver_cpp_test_pressure_newton_standalone PRIVATE Eigen3::Eigen)
    target_compile_options(vtsimnx_solver_cpp_test_pressure_newton_standalone PRIVATE -Wall -Wextra)
    add_test(NAME vtsimnx_solver_cpp_test_pressure_newton_standalone
        COMMAND vtsimnx_solver_cpp_test_pressure_newton_standalone)
    add_executable(vtsimnx_solver_cpp_test_pressure_mixed_passive_standalone
        tests_cpp/test_pressure_mixed_passive_standalone.cpp
        core/ventilation/pressure_mixed_passive.cpp
        core/ventilation/pressure_newton.cpp)
    target_link_libraries(vtsimnx_solver_cpp_test_pressure_mixed_passive_standalone PRIVATE Eigen3::Eigen)
    target_compile_options(vtsimnx_solver_cpp_test_pressure_mixed_passive_standalone PRIVATE -Wall -Wextra)
    add_test(NAME vtsimnx_solver_cpp_test_pressure_mixed_passive_standalone
        COMMAND vtsimnx_solver_cpp_test_pressure_mixed_passive_standalone)
    # Production residual assembly uses real graph/flow laws without the Ceres
    # adapter or the vtsimnx_core library.
    add_executable(vtsimnx_solver_cpp_test_pressure_native_assembly
        tests_cpp/test_pressure_native_assembly.cpp
        core/ventilation/pressure_newton.cpp)
    target_link_libraries(vtsimnx_solver_cpp_test_pressure_native_assembly PRIVATE Boost::boost Eigen3::Eigen)
    target_compile_options(vtsimnx_solver_cpp_test_pressure_native_assembly PRIVATE -Wall -Wextra)
    add_test(NAME vtsimnx_solver_cpp_test_pressure_native_assembly
        COMMAND vtsimnx_solver_cpp_test_pressure_native_assembly)
    # Physical acceptance and setup must compile without Ceres headers or linkage.
    add_executable(vtsimnx_solver_cpp_test_pressure_result_standalone
        tests_cpp/test_pressure_result_standalone.cpp)
    add_test(NAME vtsimnx_solver_cpp_test_pressure_result_standalone
        COMMAND vtsimnx_solver_cpp_test_pressure_result_standalone)
    set(SOLVER_CPP_TESTS
        flow_math
        dry_coupling
        refrigerant_calculator
        fan_jacobian_sweep
        parser_thermal_branches
        parser_branches_validation
        parser_nodes_mode
        parser_nodes_required
        input_series
        thermal_linear_utils
        thermal_direct_cache
        thermal_change_notify
        thermal_direct_aircon_toggle
        thermal_direct_lu_fallback
        thermal_constant_rows
        thermal_acceptance_defect
        thermal_deferred_breakdown
        thermal_advection_sign
        moist_enthalpy_advection
        moist_transport_jacobian
        moist_pt_balance
        thermal_enable
        pressure_constraints
        pressure_sparse_blocks
        pressure_solver_safety
        ventilation_tolerance_knobs
        pressure_acceptance_coupling
        wind_pressure_continuation
        vent_parallel_branch_flow_rates
        vent_mass_balance_diagnostics
        vent_mass_balance_mode
        flow_rate_key_collision
        network_rebuild
        transport_humidity_concentration
        concentration_exponential
        humidity_enable_zero_cap
        core_physics_known_solutions
        acmodel_core
        room_ac_catalog_cop
        aircon_controller
        aircon_capacity
        aircon_airflow
        aircon_latent
        aircon_power
        aircon_mass_flow
        hrv_controller
        app_smoke
        artifact_io_strict
        data_profile
        simulation_control_flow
        simulation_runner_integration
        archenv_parity
        outer_flow_rate
    )
    # Only the legacy adapter comparisons require Ceres.
    set(adapter_tests pressure_constraints pressure_sparse_blocks vent_mass_balance_mode vent_parallel_branch_flow_rates)
    find_package(Ceres QUIET)
    if(NOT Ceres_FOUND)
        message(STATUS "Ceres unavailable: omitting adapter tests: ${adapter_tests}")
        list(REMOVE_ITEM SOLVER_CPP_TESTS ${adapter_tests})
    endif()
    foreach(name IN LISTS SOLVER_CPP_TESTS)
        set(target vtsimnx_solver_cpp_test_${name})
        add_executable(${target} tests_cpp/test_${name}.cpp)
        target_link_libraries(${target} PRIVATE vtsimnx_core)
        if(name IN_LIST adapter_tests)
            target_sources(${target} PRIVATE core/ventilation/pressure_constraints.cpp)
            target_link_libraries(${target} PRIVATE ceres)
        endif()
        target_compile_options(${target} PRIVATE -Wall -Wextra)
        add_test(NAME ${target} COMMAND ${target})
    endforeach()
    target_compile_definitions(vtsimnx_solver_cpp_test_acmodel_core PRIVATE
        RAC_REFERENCE_FULL_TSV_PATH="${CMAKE_CURRENT_SOURCE_DIR}/tests_cpp/data/rac_reference_full.tsv")
    target_compile_definitions(vtsimnx_solver_cpp_test_room_ac_catalog_cop PRIVATE
        ROOM_AC_CATALOG_CSV_PATH="${CMAKE_CURRENT_SOURCE_DIR}/../../vtsimnx/models/room_ac/catalog_2026.csv"
        ROOM_AC_COP_RECORD_JSON_PATH="${CMAKE_CURRENT_SOURCE_DIR}/../../docs/records/validation/room_ac_catalog_cop_2026-12-14.json")
endif()
