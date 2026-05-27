cmake_minimum_required(VERSION 3.14)
project(seal_inference VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(SEAL 4.1 REQUIRED PATHS "${CMAKE_SOURCE_DIR}/../../seal_install" NO_DEFAULT_PATH)

find_package(Threads REQUIRED)

set(SOURCES
    src/main.cpp
    src/secure_ops/seal_context_manager.cpp
    src/classifiers/encrypted_lr.cpp
    src/classifiers/encrypted_svm.cpp
    src/classifiers/encrypted_knn.cpp
    src/classifiers/encrypted_nb.cpp
)

add_executable(${PROJECT_NAME} ${SOURCES})

target_compile_options(${PROJECT_NAME} PRIVATE 
    -iquote "${CMAKE_SOURCE_DIR}/../../seal_install/include/SEAL-4.1"
)

target_include_directories(${PROJECT_NAME} BEFORE PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)

target_link_libraries(${PROJECT_NAME} PRIVATE
    SEAL::seal
    Threads::Threads
)

if(APPLE)
    target_compile_options(${PROJECT_NAME} PRIVATE -O3 -march=native)
endif()
