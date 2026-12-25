message(STATUS "CMAKE_SOURCE_DIR: ${CMAKE_SOURCE_DIR}")
message(STATUS "CMAKE_BINARY_DIR: ${CMAKE_BINARY_DIR}")
message(STATUS "PROJECT_SOURCE_DIR: ${PROJECT_SOURCE_DIR}")
message(STATUS "PROJECT_BINARY_DIR: ${PROJECT_BINARY_DIR}")
message(STATUS "CMake version: ${CMAKE_VERSION}")
message(STATUS "CMAKE_SYSTEM: ${CMAKE_SYSTEM}")
message(STATUS "CMAKE_SYSTEM_NAME: ${CMAKE_SYSTEM_NAME}")
message(STATUS "CMAKE_SYSTEM_VERSION: ${CMAKE_SYSTEM_VERSION}")
message(STATUS "CMAKE_SYSTEM_PROCESSOR: ${CMAKE_SYSTEM_PROCESSOR}")

include("${CMAKE_CURRENT_LIST_DIR}/source-identity.cmake")
set(SHERPA_ONNX_SOURCE_IDENTITY_HEADER
  "${PROJECT_BINARY_DIR}/generated/sherpa-onnx-build-version.h")
sherpa_onnx_source_identity("${PROJECT_SOURCE_DIR}" "${PROJECT_BINARY_DIR}"
  "${SHERPA_ONNX_SOURCE_IDENTITY_HEADER}")
message(STATUS "sherpa-onnx source identity: ${SHERPA_ONNX_GIT_SHA1}")
message(STATUS "sherpa-onnx git date: ${SHERPA_ONNX_GIT_DATE}")
add_custom_target(sherpa-onnx-source-identity
  COMMAND "${CMAKE_COMMAND}"
    "-DSHERPA_IDENTITY_SOURCE_DIR:PATH=${PROJECT_SOURCE_DIR}"
    "-DSHERPA_IDENTITY_BINARY_DIR:PATH=${PROJECT_BINARY_DIR}"
    "-DSHERPA_IDENTITY_OUTPUT_FILE:FILEPATH=${SHERPA_ONNX_SOURCE_IDENTITY_HEADER}"
    "-DGIT_EXECUTABLE:FILEPATH=${GIT_EXECUTABLE}"
    "-DCMAKE_DISABLE_FIND_PACKAGE_Git:BOOL=${CMAKE_DISABLE_FIND_PACKAGE_Git}"
    -P "${PROJECT_SOURCE_DIR}/cmake/source-identity.cmake"
  BYPRODUCTS "${SHERPA_ONNX_SOURCE_IDENTITY_HEADER}"
  VERBATIM)

if(UNIX AND NOT APPLE)
  execute_process(COMMAND
    lsb_release -sd
    OUTPUT_VARIABLE SHERPA_ONNX_OS
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )
elseif(APPLE)
  execute_process(COMMAND
    sw_vers -productName
    OUTPUT_VARIABLE _product_name
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )

  execute_process(COMMAND
    sw_vers -productVersion
    OUTPUT_VARIABLE _product_version
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )

  execute_process(COMMAND
    sw_vers -buildVersion
    OUTPUT_VARIABLE _build_version
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )
  set(SHERPA_ONNX_OS "${_product_name} ${_product_version} ${_build_version}")
elseif(WIN32)
  # Try PowerShell first to get OS name + version
  execute_process(
    COMMAND powershell -NoProfile -Command "(Get-CimInstance Win32_OperatingSystem).Caption + ' ' + (Get-CimInstance Win32_OperatingSystem).Version"
    OUTPUT_VARIABLE SHERPA_ONNX_OS
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
  )

  if(NOT SHERPA_ONNX_OS)
    message(WARNING "PowerShell not available, falling back to cmd /c ver")
    # Fallback: cmd.exe /c ver (only version info, less detailed)
    execute_process(
      COMMAND cmd /c ver
      OUTPUT_VARIABLE _cmd_out
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET
    )
    string(REPLACE "\r" "" _cmd_out "${_cmd_out}")
    if(_cmd_out)
      set(SHERPA_ONNX_OS "Windows ${_cmd_out}")
    else()
      set(SHERPA_ONNX_OS "Windows (version unknown)")
    endif()
  endif()
else()
  set(SHERPA_ONNX_OS "Unknown")
endif()
message(STATUS "OS used to build sherpa-onnx: ${SHERPA_ONNX_OS}")

if(CMAKE_CXX_COMPILER)
  message(STATUS "C++ compiler: ${CMAKE_CXX_COMPILER}")
  if(CMAKE_CXX_COMPILER_ID)
    message(STATUS "C++ compiler ID: ${CMAKE_CXX_COMPILER_ID}")
    message(STATUS "C++ compiler version: ${CMAKE_CXX_COMPILER_VERSION}")
  endif()
endif()

if(CMAKE_C_COMPILER)
  message(STATUS "C compiler: ${CMAKE_C_COMPILER}")
  if(CMAKE_C_COMPILER_ID)
    message(STATUS "C compiler ID: ${CMAKE_C_COMPILER_ID}")
    message(STATUS "C compiler version: ${CMAKE_C_COMPILER_VERSION}")
  endif()
endif()
