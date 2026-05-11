cmake_minimum_required(VERSION 3.16)

project(PocketTTSC VERSION 0.1.0 LANGUAGES CXX)

include(CTest)
find_package(Python3 COMPONENTS Interpreter REQUIRED)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT DEFINED ONNXRUNTIME_ROOT)
    set(ONNXRUNTIME_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime")
endif()

get_filename_component(ONNXRUNTIME_ROOT "${ONNXRUNTIME_ROOT}" ABSOLUTE)

set(ONNXRUNTIME_INCLUDE_DIR "${ONNXRUNTIME_ROOT}/build/native/include")
set(ONNXRUNTIME_LIB_DIR "${ONNXRUNTIME_ROOT}/runtimes/win-x64/native")
set(ONNXRUNTIME_LIB "${ONNXRUNTIME_LIB_DIR}/onnxruntime.lib")
set(ONNXRUNTIME_DLL "${ONNXRUNTIME_LIB_DIR}/onnxruntime.dll")
set(ONNXRUNTIME_SHARED_DLL "${ONNXRUNTIME_LIB_DIR}/onnxruntime_providers_shared.dll")

if(NOT EXISTS "${ONNXRUNTIME_INCLUDE_DIR}/onnxruntime_cxx_api.h")
    message(FATAL_ERROR "ONNX Runtime headers not found. Expected extracted package under ${ONNXRUNTIME_ROOT}")
endif()

if(NOT EXISTS "${ONNXRUNTIME_LIB}")
    message(FATAL_ERROR "ONNX Runtime import library not found in ${ONNXRUNTIME_LIB_DIR}")
endif()

add_library(pocket_tts_core STATIC
    src/pocket_tts_engine.cpp
)

target_include_directories(pocket_tts_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE
        ${ONNXRUNTIME_INCLUDE_DIR}
)

target_compile_definitions(pocket_tts_core PRIVATE POCKET_TTS_C_ENABLE_ORT=1)

target_link_libraries(pocket_tts_core PRIVATE ${ONNXRUNTIME_LIB})

if(MSVC)
    target_compile_options(pocket_tts_core PRIVATE /W4 /permissive-)
else()
    target_compile_options(pocket_tts_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(pocket_tts_c_demo examples/demo_cpp.cpp)
target_link_libraries(pocket_tts_c_demo PRIVATE pocket_tts_core)

add_executable(pocket_tts_cli examples/pocket_tts_cli.cpp)
target_link_libraries(pocket_tts_cli PRIVATE pocket_tts_core)

add_executable(pocket_tts_smoke_test tests/test_smoke.cpp)
target_link_libraries(pocket_tts_smoke_test PRIVATE pocket_tts_core)

set_target_properties(pocket_tts_c_demo pocket_tts_cli pocket_tts_smoke_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

add_custom_command(TARGET pocket_tts_c_demo POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${ONNXRUNTIME_DLL}"
        "$<TARGET_FILE_DIR:pocket_tts_c_demo>/onnxruntime.dll"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${ONNXRUNTIME_SHARED_DLL}"
        "$<TARGET_FILE_DIR:pocket_tts_c_demo>/onnxruntime_providers_shared.dll"
)

add_custom_command(TARGET pocket_tts_cli POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${ONNXRUNTIME_DLL}"
        "$<TARGET_FILE_DIR:pocket_tts_cli>/onnxruntime.dll"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${ONNXRUNTIME_SHARED_DLL}"
        "$<TARGET_FILE_DIR:pocket_tts_cli>/onnxruntime_providers_shared.dll"
)

add_custom_command(TARGET pocket_tts_smoke_test POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${ONNXRUNTIME_DLL}"
        "$<TARGET_FILE_DIR:pocket_tts_smoke_test>/onnxruntime.dll"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${ONNXRUNTIME_SHARED_DLL}"
        "$<TARGET_FILE_DIR:pocket_tts_smoke_test>/onnxruntime_providers_shared.dll"
)

if(BUILD_TESTING)
    add_test(NAME pocket_tts_smoke_test COMMAND pocket_tts_smoke_test)
    set_tests_properties(pocket_tts_smoke_test PROPERTIES
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    )

    add_test(
        NAME pocket_tts_python_cpp_regression
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_python_cpp_regression.py
    )
    set_tests_properties(pocket_tts_python_cpp_regression PROPERTIES
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    )

    add_test(
        NAME pocket_tts_voice_encoder_regression
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_voice_encoder_regression.py
    )
    set_tests_properties(pocket_tts_voice_encoder_regression PROPERTIES
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    )

    add_test(
        NAME pocket_tts_failure_cases
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_failure_cases.py
    )
    set_tests_properties(pocket_tts_failure_cases PROPERTIES
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    )
endif()
