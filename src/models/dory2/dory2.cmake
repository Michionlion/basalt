add_library(dory2_kernels STATIC src/models/dory2/recurrent.cu)
target_include_directories(dory2_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(dory2_kernels PUBLIC ${_gpu_runtime_target})

add_library(model_dory2 STATIC src/models/dory2/adapter.cpp src/models/dory2/model.cpp
  src/models/dory2/session.cpp src/models/dory2/forward.cpp src/models/dory2/cache.cpp)
target_include_directories(model_dory2 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
  PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_dory2 PUBLIC model tokenizer engine_session dory2_kernels session_core kernels window_gemm
  core ${_gpu_runtime_target})

if(BUILD_TESTING)
  add_executable(dory2_delta_test tests/models/dory2/delta_test.cpp)
  target_include_directories(dory2_delta_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(dory2_delta_test PRIVATE dory2_kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME dory2_delta COMMAND dory2_delta_test)
  add_executable(dory2_forward_test tests/models/dory2/forward_test.cpp)
  target_link_libraries(dory2_forward_test PRIVATE model_dory2 model_file grammar ${_gpu_runtime_target})
  target_include_directories(dory2_forward_test PRIVATE ${_gpu_include_directories})
  basalt_gpu_test(NAME dory2_forward COMMAND dory2_forward_test)
endif()
