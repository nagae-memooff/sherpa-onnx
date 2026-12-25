# This script only reads Git/source files and writes one build-directory header.
# Run before compilation too: a new HEAD need not trigger CMake reconfiguration.
set(_SHERPA_ONNX_IDENTITY_MODULE_DIR "${CMAKE_CURRENT_LIST_DIR}")

function(sherpa_onnx_source_identity source_dir binary_dir output_file)
  get_filename_component(source_dir "${source_dir}" REALPATH)
  get_filename_component(binary_dir "${binary_dir}" ABSOLUTE)
  set(_paths ".")
  file(RELATIVE_PATH _binary_relative "${source_dir}" "${binary_dir}")
  if(NOT _binary_relative STREQUAL "" AND
      NOT _binary_relative MATCHES "^\\.\\.(/|$)" AND
      NOT IS_ABSOLUTE "${_binary_relative}")
    # An arbitrary in-tree build directory need not appear in .gitignore.
    list(APPEND _paths ":(exclude)${_binary_relative}")
  elseif(_binary_relative STREQUAL "")
    # Also support the existing in-source build mode without hashing our output.
    foreach(_generated generated CMakeFiles CMakeCache.txt cmake_install.cmake
        CTestTestfile.cmake Makefile build.ninja .ninja_deps .ninja_log)
      list(APPEND _paths ":(exclude)${_generated}")
    endforeach()
  endif()

  set(_git_ok FALSE)
  set(_reason "Git metadata is unavailable")
  find_package(Git QUIET)
  # Do not accidentally attribute an unpacked archive to its enclosing repo.
  if(Git_FOUND AND EXISTS "${source_dir}/.git")
    execute_process(
      COMMAND "${GIT_EXECUTABLE}" rev-parse --verify HEAD
      WORKING_DIRECTORY "${source_dir}"
      RESULT_VARIABLE _head_rc OUTPUT_VARIABLE _head
      ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE)
    string(LENGTH "${_head}" _head_length)
    if(_head_rc EQUAL 0 AND _head MATCHES "^[0-9a-f]+$" AND
        (_head_length EQUAL 40 OR _head_length EQUAL 64))
      execute_process(
        COMMAND "${GIT_EXECUTABLE}" --no-optional-locks status --porcelain=v1 --untracked-files=normal
          --ignore-submodules=none -- ${_paths}
        WORKING_DIRECTORY "${source_dir}"
        RESULT_VARIABLE _status_rc OUTPUT_VARIABLE _status ERROR_QUIET)
      execute_process(
        COMMAND "${GIT_EXECUTABLE}" show -s --format=%cI HEAD
        WORKING_DIRECTORY "${source_dir}"
        RESULT_VARIABLE _date_rc OUTPUT_VARIABLE _date
        ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE)
      if(_status_rc EQUAL 0 AND _date_rc EQUAL 0 AND
          _date MATCHES "^[0-9T:+-]+$")
        set(_git_ok TRUE)
        set(SHERPA_ONNX_GIT_SHA1 "${_head}")
        set(SHERPA_ONNX_GIT_DATE "${_date}")
        if(NOT _status STREQUAL "")
          execute_process(
            COMMAND "${GIT_EXECUTABLE}" diff --no-ext-diff --no-textconv
              --no-color --no-renames --binary HEAD -- ${_paths}
            WORKING_DIRECTORY "${source_dir}"
            RESULT_VARIABLE _diff_rc OUTPUT_VARIABLE _diff ERROR_QUIET)
          execute_process(
            COMMAND "${GIT_EXECUTABLE}" -c core.quotepath=false ls-files
              --others --exclude-standard -- ${_paths}
            WORKING_DIRECTORY "${source_dir}"
            RESULT_VARIABLE _files_rc OUTPUT_VARIABLE _untracked ERROR_QUIET)
          if(_diff_rc EQUAL 0 AND _files_rc EQUAL 0)
            # Hash contents, not timestamps: different dirty source states must
            # not share one generic "-dirty" cache identity.
            if(_untracked MATCHES "[;\\\\\"]")
              message(FATAL_ERROR
                "Cannot safely represent untracked paths in source identity")
            endif()
            string(REPLACE "\r\n" "\n" _untracked "${_untracked}")
            string(REPLACE "\n" ";" _untracked "${_untracked}")
            list(SORT _untracked)
            set(_manifest "")
            foreach(_file IN LISTS _untracked)
              if(_file STREQUAL "")
                continue()
              endif()
              if(IS_SYMLINK "${source_dir}/${_file}")
                file(READ_SYMLINK "${source_dir}/${_file}" _link)
                string(APPEND _manifest "link:${_file}:${_link}\n")
              endif()
              if(EXISTS "${source_dir}/${_file}" AND
                  NOT IS_DIRECTORY "${source_dir}/${_file}")
                file(SHA256 "${source_dir}/${_file}" _digest)
                string(APPEND _manifest "${_file}:${_digest}\n")
              else()
                message(FATAL_ERROR
                  "Cannot read untracked source identity input: ${_file}")
              endif()
            endforeach()
            string(SHA256 _dirty_digest "${_diff}\n${_manifest}")
            set(SHERPA_ONNX_GIT_SHA1 "${_head}-dirty-${_dirty_digest}")
            string(APPEND SHERPA_ONNX_GIT_DATE " (dirty)")
          else()
            set(_git_ok FALSE)
            set(_reason "Git could not read the dirty source state")
          endif()
        endif()
      endif()
    endif()
  endif()

  if(NOT _git_ok)
    # Without Git, cover the core implementations and their CMake inputs.
    # Ignore generated build trees; never encode wall-clock times or host paths.
    file(GLOB_RECURSE _files LIST_DIRECTORIES FALSE RELATIVE "${source_dir}"
      "${source_dir}/sherpa-onnx/*.cc" "${source_dir}/sherpa-onnx/*.cpp"
      "${source_dir}/sherpa-onnx/*.c" "${source_dir}/sherpa-onnx/*.h"
      "${source_dir}/sherpa-onnx/*.hpp" "${source_dir}/sherpa-onnx/*.inc"
      "${source_dir}/sherpa-onnx/*.m" "${source_dir}/sherpa-onnx/*.mm"
      "${source_dir}/sherpa-onnx/CMakeLists.txt" "${source_dir}/cmake/*")
    list(APPEND _files "CMakeLists.txt")
    list(SORT _files)
    set(_manifest "")
    foreach(_file IN LISTS _files)
      if(NOT _binary_relative STREQUAL "" AND
          NOT _binary_relative MATCHES "^\\.\\.(/|$)")
        string(FIND "${_file}" "${_binary_relative}/" _in_binary)
        if(_in_binary EQUAL 0)
          continue()
        endif()
      endif()
      if(IS_SYMLINK "${source_dir}/${_file}")
        file(READ_SYMLINK "${source_dir}/${_file}" _link)
        string(APPEND _manifest "link:${_file}:${_link}\n")
      endif()
      file(SHA256 "${source_dir}/${_file}" _digest)
      string(APPEND _manifest "${_file}:${_digest}\n")
    endforeach()
    string(SHA256 _archive_digest "${_manifest}")
    set(SHERPA_ONNX_GIT_SHA1 "source-archive-sha256-${_archive_digest}")
    set(SHERPA_ONNX_GIT_DATE "unknown (source archive)")
    message(WARNING "${_reason}; using ${SHERPA_ONNX_GIT_SHA1}")
  endif()

  get_filename_component(_output_dir "${output_file}" DIRECTORY)
  file(MAKE_DIRECTORY "${_output_dir}")
  # configure_file preserves the timestamp when the identity has not changed.
  configure_file("${_SHERPA_ONNX_IDENTITY_MODULE_DIR}/source-identity.h.in"
    "${output_file}" @ONLY)
  set(SHERPA_ONNX_GIT_SHA1 "${SHERPA_ONNX_GIT_SHA1}" PARENT_SCOPE)
  set(SHERPA_ONNX_GIT_DATE "${SHERPA_ONNX_GIT_DATE}" PARENT_SCOPE)
endfunction()

if(CMAKE_SCRIPT_MODE_FILE STREQUAL CMAKE_CURRENT_LIST_FILE)
  if(NOT DEFINED SHERPA_IDENTITY_SOURCE_DIR OR
      NOT DEFINED SHERPA_IDENTITY_BINARY_DIR OR
      NOT DEFINED SHERPA_IDENTITY_OUTPUT_FILE)
    message(FATAL_ERROR "Source identity requires source, binary and output paths")
  endif()
  sherpa_onnx_source_identity("${SHERPA_IDENTITY_SOURCE_DIR}"
    "${SHERPA_IDENTITY_BINARY_DIR}" "${SHERPA_IDENTITY_OUTPUT_FILE}")
endif()
