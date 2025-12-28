cmake_minimum_required(VERSION 3.16)
project(ORB_Stereo_VO)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Release)

# IDE 인텔리센스 지원을 위해 컴파일 명령 내보내기
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ----------------------------------------------------------------------------
# 1. Dependencies
# ----------------------------------------------------------------------------
find_package(OpenCV 4 REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(Sophus REQUIRED)
find_package(Pangolin REQUIRED)

# [Fix] Sophus가 타겟 없이 헤더만 있는 경우 대응
if(NOT TARGET Sophus::Sophus)
    add_library(Sophus::Sophus INTERFACE IMPORTED)
    target_include_directories(Sophus::Sophus INTERFACE ${Sophus_INCLUDE_DIRS})
endif()

# [Fix] G2O 헤더 탐색
find_path(G2O_INCLUDE_DIR NAMES g2o/core/base_vertex.h
    PATHS /usr/include /usr/local/include
)
if(NOT G2O_INCLUDE_DIR)
    message(FATAL_ERROR "G2O headers not found. Please install g2o.")
endif()

# ----------------------------------------------------------------------------
# 2. Build Settings
# ----------------------------------------------------------------------------
include_directories(
    ${PROJECT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
    ${EIGEN3_INCLUDE_DIR}
    ${Sophus_INCLUDE_DIRS}
    ${G2O_INCLUDE_DIR}
    ${Pangolin_INCLUDE_DIRS}
)

# ----------------------------------------------------------------------------
# 3. Core Library (orb_vo)
# ----------------------------------------------------------------------------
file(GLOB_RECURSE SOURCES "src/*.cpp")

add_library(orb_vo ${SOURCES})

# G2O 라이브러리 (Ubuntu 기본 패키지명)
set(G2O_LIBS g2o_core g2o_stuff g2o_types_sba g2o_types_slam3d g2o_csparse_extension)

target_link_libraries(orb_vo PUBLIC
    ${OpenCV_LIBS}
    Sophus::Sophus
    ${Pangolin_LIBRARIES}
    ${G2O_LIBS}
    GL GLU
)

# ----------------------------------------------------------------------------
# 4. Executable (Example)
# ----------------------------------------------------------------------------
add_executable(run_stereo_kitti examples/run_stereo_kitti.cpp)
target_link_libraries(run_stereo_kitti PRIVATE orb_vo)