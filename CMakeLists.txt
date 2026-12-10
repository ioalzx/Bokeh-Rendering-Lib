cmake_minimum_required(VERSION 3.16)
project(bokeh_from_depth LANGUAGES CXX)

find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc imgcodecs stitching)

add_library(bokeh_from_depth_lib SHARED bokeh_utils.cpp)
target_compile_features(bokeh_from_depth_lib PUBLIC cxx_std_17)
target_include_directories(bokeh_from_depth_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(bokeh_from_depth_lib PUBLIC ${OpenCV_LIBS})
set_target_properties(bokeh_from_depth_lib PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)

add_executable(bokeh_from_depth main.cpp)
target_link_libraries(bokeh_from_depth PRIVATE bokeh_from_depth_lib)

include(CTest)
set(bokeh_targets bokeh_from_depth_lib bokeh_from_depth)
if(BUILD_TESTING)
    add_executable(bokeh_e2e tests/e2e.cpp)
    target_link_libraries(bokeh_e2e PRIVATE bokeh_from_depth_lib)
    list(APPEND bokeh_targets bokeh_e2e)
    add_test(NAME bokeh_e2e COMMAND ${CMAKE_COMMAND}
        -DCLI=$<TARGET_FILE:bokeh_from_depth> -DVERIFY=$<TARGET_FILE:bokeh_e2e>
        -DSAMPLES=${CMAKE_CURRENT_SOURCE_DIR} -DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/e2e.cmake)
endif()

foreach(target IN LISTS bokeh_targets)
    set_target_properties(${target} PROPERTIES
        CXX_STANDARD 17 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS OFF)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endforeach()
