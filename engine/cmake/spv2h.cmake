# engine/cmake/spv2h.cmake - embed a .spv file as a C header (the tools/vk-helper `xxd -i`
# pattern, made portable).  Used by strata_gpu_engine.cmake for the Vulkan expert tier's
# shaders: glslc compiles tools/vk-shaders/*.comp at build time and this writes the bytes
# into <sym>_spv.h as `static const unsigned char <sym>[]` plus `<sym>_len`.
#
# Invoke: cmake -DIN=<file.spv> -DOUT=<file_spv.h> -DSYM=<name> -P spv2h.cmake
if(NOT DEFINED IN OR NOT DEFINED OUT OR NOT DEFINED SYM)
  message(FATAL_ERROR "spv2h.cmake needs -DIN= -DOUT= -DSYM=")
endif()
file(READ "${IN}" _hex HEX)
string(LENGTH "${_hex}" _hexlen)
math(EXPR _bytes "${_hexlen} / 2")
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," _list "${_hex}")
file(WRITE "${OUT}"
  "// generated from ${IN} by engine/cmake/spv2h.cmake - do not edit, do not commit.\n"
  "// The SPIR-V of a tools/vk-shaders compute shader, compiled by glslc at build time.\n"
  "#pragma once\n"
  "#include <cstddef>\n"
  "static const unsigned char ${SYM}[] = {${_list}};\n"
  "static const size_t ${SYM}_len = ${_bytes};\n")
