# Each native architecture builds a self-contained set of loadable modules.
# Kernels remain unloaded unless an EXL3 checkpoint is selected at runtime.
if(NOT CUTEAFD_ENABLE_CUDA)
  message(FATAL_ERROR "EXL3 AOT requires CUDA")
endif()
if(CUTEAFD_CUDA_ARCHITECTURES STREQUAL "120" OR CUTEAFD_CUDA_ARCHITECTURES STREQUAL "120f")
  set(CUTEAFD_EXL3_ROLE coordinator)
  set(CUTEAFD_EXL3_LAYOUTS rtx-tp1 rtx-tp2)
elseif(CUTEAFD_CUDA_ARCHITECTURES STREQUAL "121")
  set(CUTEAFD_EXL3_ROLE spark)
  set(CUTEAFD_EXL3_LAYOUTS)  # Checkpoint-derived widths select Spark layouts below.
else()
  message(FATAL_ERROR "EXL3 AOT requires a single native SM120 or SM121 target")
endif()
set(CUTEAFD_EXL3_CAPACITIES "1;16;80;256;1024;2048;2752;4096" CACHE STRING "EXL3 batch capacities to package")
# Decode capacities (1..80) run the cooperative kernel, which computes a whole
# K reduction per CTA and needs equal tiles only through one CTA thread count:
# this width's decode exports resolve (64,128,64,128), so only equal-N tiles are
# legal there and an FC2 N256 request is rejected at export. Prefill capacities
# (>80) run the warp-specialized kernel and accept the profile's measured tile.
set(CUTEAFD_EXL3_TILES "" CACHE STRING "Per-profile EXL3 tiles, for example tp3-width768=16+80:64,256,64,256 or tp3-width768=all:128,128,128,128")
# Operator A/B of the Spark decode exports' memory schedule and residency. This
# rule reads both at configure time and passes them to package_exl3_aot.py as
# --decode-schedule/--decode-occupancy. Both are unset by default, both keep
# the products, sums and loads (bit-identical output), and both are Spark-only
# (a coordinator build refuses them: its tree compiles for 188 SMs and may run on
# a smaller card). They are recorded on the config stamp AND passed on the export
# command line, so a warm tree can never re-export a different recipe than the one
# it recorded:
# The V4.1 Spark TP2 K2/K3 and K2.5/K3 package bakes the measured decode recipe
# into its default m1/m16/m80 exports (pure evict-first hint; m1/m80 two CTAs/SM),
# so leaving these variables unset reproduces the old package. They remain
# optional operator overrides for experiments; changing them changes the recipe
# stamp, and a stale native cache must be cleared.
#   CUTEAFD_EXL3_DECODE_SCHEDULE=evict-first   every decode capacity stages its
#     weight words L2 evict-first (GB10 measured 1.6-7.3% shorter calls at
#     1-80 rows); a preset name or l2/pf1/pf2/pdl list also works, and
#     `default` drops a hint a family packages by default.
#   CUTEAFD_EXL3_DECODE_OCCUPANCY=1+80=2   those decode capacities run two CTAs
#     per SM (48 SMs -> a 96-CTA cooperative grid); scope it, because a decode
#     capacity whose tile needs 256 threads cannot hold two CTAs.
#   CUTEAFD_EXL3_WS_INPUT_STAGES=4   prefill capacities (>80) keep four
#     input-row ring stages instead of the resolved 3/2 (GB10 measured FC1 at
#     m2752 7.75 -> 6.93 ms on GLM width 512, bit-identical).
# CUTEAFD_EXL3_ROUTE_BLOCKS=CAP=BLOCKS[,..] (also passed as --route-blocks and
# stamped, like the three above, so a warm tree cannot re-export a stale block)
# retargets one capacity's packed-route M block at decode or prefill. Decode uses
# it to fill the M16 MMA; prefill is already at its optimum at the default 64,
# because each extra block re-reads that expert's weights and the WS kernel
# issues no MMA work for a block's empty M16 fragments (`occupied = (valid+15)//16`).
# The A/B builds two packages and compares them with the Spark replay
# (third_party/sparkinfer/benchmarks/spark_expert_replay.py). Export the variables
# before cmake configures this tree, not only before ninja runs.
if(DEFINED ENV{CUTEAFD_V41_K25_PREFILL} AND NOT "$ENV{CUTEAFD_V41_K25_PREFILL}" STREQUAL ""
   AND NOT "$ENV{CUTEAFD_V41_K25_PREFILL}" MATCHES "^(coop|ws)$")
  message(FATAL_ERROR "CUTEAFD_V41_K25_PREFILL must be coop or ws, got: $ENV{CUTEAFD_V41_K25_PREFILL}")
endif()
set(CUTEAFD_EXL3_RECIPE_ENVS
  "$ENV{CUTEAFD_EXL3_DECODE_SCHEDULE}|$ENV{CUTEAFD_EXL3_DECODE_OCCUPANCY}|$ENV{CUTEAFD_EXL3_WS_INPUT_STAGES}|$ENV{CUTEAFD_EXL3_ROUTE_BLOCKS}")
if(NOT "$ENV{CUTEAFD_V41_K25_PREFILL}" STREQUAL "")
  string(APPEND CUTEAFD_EXL3_RECIPE_ENVS "|k25-prefill=$ENV{CUTEAFD_V41_K25_PREFILL}")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/../scripts/build/spark-package-ranges.json")
set(CUTEAFD_EXL3_TILE_ARGS)
foreach(tile IN LISTS CUTEAFD_EXL3_TILES)
  if(NOT tile MATCHES "^([A-Za-z0-9._+-]+)=(all|[0-9]+(\\+[0-9]+)*):([0-9]+,[0-9]+,[0-9]+,[0-9]+)$")
    message(FATAL_ERROR "EXL3 tile override must be PROFILE=CAPACITIES:FC1_K,FC1_N,FC2_K,FC2_N: ${tile}")
  endif()
  list(APPEND CUTEAFD_EXL3_TILE_ARGS --tile "${tile}")
endforeach()
# The package must contain every layout this build advertises. Recording the
# request in the manifest is what lets a partial Spark export fail the build (and a
# v10 image verify) instead of shipping a package the launcher cannot serve.
list(JOIN CUTEAFD_EXL3_LAYOUTS "," CUTEAFD_EXL3_REQUIRE_LAYOUTS)
set(CUTEAFD_EXL3_REQUIRE_ARGS --require-layout "${CUTEAFD_EXL3_REQUIRE_LAYOUTS}")
# A Make-based tree never restates a custom command's command line, so changing
# capacities, layouts or tiles would otherwise reuse a warm package. This generated
# file exists only as a dependency, exactly like the expert width stamp:
# `file(GENERATE)` rewrites it only when its content changes, so the timestamp moves
# precisely when the resolved configuration for this family moves.
list(JOIN CUTEAFD_EXL3_CAPACITIES "," CUTEAFD_EXL3_CAPACITIES_ARG)
list(GET CUDAToolkit_INCLUDE_DIRS 0 CUTEAFD_EXL3_CUDA_INCLUDE)
set(CUTEAFD_EXL3_TOOL "${CMAKE_CURRENT_SOURCE_DIR}/../python/tools/aot/package_exl3_aot.py")
# EXL3 exports run on CPU with meta buffers and host-wide CPU worker admission
# (python/tools/lib/_export_jobs.py), so families do not need GPU-arena chaining.
set(CUTEAFD_EXL3_FAMILY_MANIFESTS)
# Other expert geometries: CUTEAFD_EXPERT_FAMILIES entries FAMILY:exl3-kTIERS
# (for example dsv4p:exl3-k23 for DeepSeek V4 Pro EXL3 K2) each build one
# exl3-FAMILY-kTIERS package with the same layouts, sliced from the family's own
# intermediate size; the daemon selects it from the checkpoint geometry.
foreach(entry IN LISTS CUTEAFD_EXPERT_FAMILIES)
  if(NOT entry MATCHES ":exl3-k")
    continue()
  endif()
  if(NOT entry MATCHES "^(dsv4p|v41|glm|glmf|qwen4|kimik3|step5|muse|ml4|inkling2|hy4f|hy4|ernie55f):exl3-k(2h|[2-6])(2h|[2-6])(-mul1)?$")
    message(FATAL_ERROR "EXL3 expert family ${entry} must be (dsv4p|v41|glm|glmf|qwen4|kimik3|step5|muse|ml4|inkling2|hy4f|hy4|ernie55f):exl3-k<tiers>[-mul1], for example dsv4p:exl3-k23 or v41:exl3-k2h3-mul1")
  endif()
  set(CUTEAFD_EXL3_GEOMETRY "${CMAKE_MATCH_1}")
  set(CUTEAFD_EXL3_TIER_FIRST "${CMAKE_MATCH_2}")
  set(CUTEAFD_EXL3_TIER_SECOND "${CMAKE_MATCH_3}")
  set(CUTEAFD_EXL3_CODEBOOK_SUFFIX "${CMAKE_MATCH_4}")
  if(CUTEAFD_EXL3_TIER_FIRST STREQUAL "2h" OR CUTEAFD_EXL3_TIER_SECOND STREQUAL "2h")
    if(NOT CUTEAFD_EXL3_CODEBOOK_SUFFIX STREQUAL "-mul1")
      message(FATAL_ERROR "EXL3 expert family ${entry}: K2.5 (2h) requires -mul1")
    endif()
    if(NOT CUTEAFD_EXL3_TIER_FIRST STREQUAL "2h" OR CUTEAFD_EXL3_TIER_SECOND MATCHES "^(2|2h)$")
      message(FATAL_ERROR "EXL3 expert family ${entry}: tiers must ascend by real bits with 2h before an integer K3..K6")
    endif()
  endif()
  set(CUTEAFD_EXL3_FAMILY_TAG "${CUTEAFD_EXL3_TIER_FIRST}${CUTEAFD_EXL3_TIER_SECOND}")
  if((CUTEAFD_EXL3_GEOMETRY STREQUAL "hy4f" OR CUTEAFD_EXL3_GEOMETRY STREQUAL "hy4" OR CUTEAFD_EXL3_GEOMETRY STREQUAL "ernie55f") AND NOT CUTEAFD_EXL3_CODEBOOK_SUFFIX STREQUAL "-mul1")
    message(FATAL_ERROR "EXL3 expert family ${entry} requires -mul1 (${CUTEAFD_EXL3_GEOMETRY} ships MUL1 only)")
  endif()
  set(CUTEAFD_EXL3_STAMP_SUFFIX "")
  set(CUTEAFD_EXL3_CODEBOOK_ARGS)
  if(CUTEAFD_EXL3_CODEBOOK_SUFFIX STREQUAL "-mul1")
    set(CUTEAFD_EXL3_STAMP_SUFFIX "_mul1")
    set(CUTEAFD_EXL3_CODEBOOK_ARGS --codebook mul1)
  endif()
  set(CUTEAFD_EXL3_FAMILY_TIERS)
  foreach(CUTEAFD_EXL3_TIER_TOKEN IN ITEMS "${CUTEAFD_EXL3_TIER_FIRST}" "${CUTEAFD_EXL3_TIER_SECOND}")
    if(CUTEAFD_EXL3_TIER_TOKEN STREQUAL "2h")
      list(APPEND CUTEAFD_EXL3_FAMILY_TIERS 25)
    else()
      list(APPEND CUTEAFD_EXL3_FAMILY_TIERS ${CUTEAFD_EXL3_TIER_TOKEN})
    endif()
  endforeach()
  set(CUTEAFD_EXL3_COMPACT_ARGS)
  list(LENGTH CUTEAFD_EXL3_FAMILY_TIERS CUTEAFD_EXL3_TIER_COUNT)
  if(CUTEAFD_EXL3_ROLE STREQUAL "spark" AND CUTEAFD_EXL3_TIER_COUNT EQUAL 2)
    set(CUTEAFD_EXL3_COMPACT_ARGS --compact-companions)
  endif()
  set(CUTEAFD_EXL3_PACKAGE "${CMAKE_CURRENT_BINARY_DIR}/exl3-${CUTEAFD_EXL3_GEOMETRY}-k${CUTEAFD_EXL3_FAMILY_TAG}${CUTEAFD_EXL3_CODEBOOK_SUFFIX}")
  set(CUTEAFD_EXL3_CONFIG_STAMP "${CMAKE_CURRENT_BINARY_DIR}/exl3_${CUTEAFD_EXL3_GEOMETRY}_k${CUTEAFD_EXL3_FAMILY_TAG}${CUTEAFD_EXL3_STAMP_SUFFIX}_config.stamp")
  set(CUTEAFD_EXL3_GEOMETRY_LAYOUTS ${CUTEAFD_EXL3_LAYOUTS})
  # Qwen's five H128 blocks split into native 384/256 coordinator profiles.
  if(CUTEAFD_EXL3_GEOMETRY STREQUAL "qwen4")
    if("rtx-tp2" IN_LIST CUTEAFD_EXL3_GEOMETRY_LAYOUTS)
      list(REMOVE_ITEM CUTEAFD_EXL3_GEOMETRY_LAYOUTS rtx-tp2)
      list(APPEND CUTEAFD_EXL3_GEOMETRY_LAYOUTS rtx-tp2-rank0 rtx-tp2-rank1)
    endif()
  endif()
  set(CUTEAFD_EXL3_PROFILE_ARGS)
  # Entries are COUNT, FAMILY=COUNT or FAMILY:FORMAT=COUNT; a
  # family none of them names keeps its packaged default layouts.
  set(requested_counts)
  foreach(count IN LISTS CUTEAFD_GENERIC_SPARK_COUNTS)
    if(count MATCHES "^([a-z0-9]+):([a-z0-9]+)=(.*)$")
      if(NOT CMAKE_MATCH_1 STREQUAL CUTEAFD_EXL3_GEOMETRY OR NOT CMAKE_MATCH_2 STREQUAL "exl3")
        continue()
      endif()
      set(count "${CMAKE_MATCH_3}")
    elseif(count MATCHES "^([a-z0-9]+)=(.*)$")
      if(NOT CMAKE_MATCH_1 STREQUAL CUTEAFD_EXL3_GEOMETRY)
        continue()
      endif()
      set(count "${CMAKE_MATCH_2}")
    endif()
    list(APPEND requested_counts "${count}")
  endforeach()
  if(CUTEAFD_EXL3_ROLE STREQUAL "spark" AND "${requested_counts}" STREQUAL "")
    file(READ "${CMAKE_CURRENT_SOURCE_DIR}/../scripts/build/spark-package-ranges.json" package_ranges)
    string(JSON count_length LENGTH "${package_ranges}" entries "${CUTEAFD_EXL3_GEOMETRY}:exl3" worlds)
    math(EXPR count_last "${count_length} - 1")
    foreach(index RANGE 0 ${count_last})
      string(JSON count GET "${package_ranges}" entries "${CUTEAFD_EXL3_GEOMETRY}:exl3" worlds ${index})
      list(APPEND requested_counts "${count}")
    endforeach()
  endif()
  if(CUTEAFD_EXL3_GEOMETRY STREQUAL "kimik3" AND CUTEAFD_EXL3_ROLE STREQUAL "coordinator")
    set(CUTEAFD_EXL3_GEOMETRY_LAYOUTS rtx-tp1 rtx-tp2)
  endif()
  if(CUTEAFD_EXL3_ROLE STREQUAL "spark" AND NOT "${requested_counts}" STREQUAL "")
    file(READ "${CMAKE_CURRENT_SOURCE_DIR}/../scripts/build/spark-package-ranges.json" package_ranges)
    string(JSON intermediate GET "${package_ranges}" entries "${CUTEAFD_EXL3_GEOMETRY}:exl3" intermediate)
    math(EXPR intermediate_blocks "${intermediate} / 128")
    set(CUTEAFD_EXL3_GEOMETRY_LAYOUTS)
    set(requested_profiles)
    foreach(count IN LISTS requested_counts)
      if(NOT count MATCHES "^[1-8]$" OR count GREATER intermediate_blocks)
        message(FATAL_ERROR "${CUTEAFD_EXL3_GEOMETRY}: TP${count} requires a nonempty H128 slice on each of 1..8 ranks")
      endif()
      math(EXPR last_rank "${count} - 1")
      foreach(rank RANGE 0 ${last_rank})
        list(APPEND CUTEAFD_EXL3_GEOMETRY_LAYOUTS "tp${count}-rank${rank}")
        math(EXPR blocks "${intermediate_blocks} / ${count}")
        math(EXPR remainder "${intermediate_blocks} % ${count}")
        if(rank LESS remainder)
          math(EXPR blocks "${blocks} + 1")
        endif()
        math(EXPR width "${blocks} * 128")
        list(APPEND requested_profiles "tp${count}-width${width}")
      endforeach()
    endforeach()
    list(REMOVE_DUPLICATES CUTEAFD_EXL3_GEOMETRY_LAYOUTS)
    list(REMOVE_DUPLICATES requested_profiles)
    foreach(profile IN LISTS requested_profiles)
      list(APPEND CUTEAFD_EXL3_PROFILE_ARGS --profile "${profile}")
    endforeach()
  endif()
  list(JOIN CUTEAFD_EXL3_GEOMETRY_LAYOUTS "," CUTEAFD_EXL3_GEOMETRY_REQUIRE)
  # Kimi K3 wave merging hands the RTX expert kernel one <=2752-row unit or
  # two or three merged units, so its coordinator package carries the 5504 and
  # 8256 extents; Spark ranks keep the per-unit ladder.
  set(CUTEAFD_EXL3_GEOMETRY_CAPACITY_LIST ${CUTEAFD_EXL3_CAPACITIES})
  if(CUTEAFD_EXL3_GEOMETRY STREQUAL "kimik3" AND CUTEAFD_EXL3_ROLE STREQUAL "coordinator")
    list(APPEND CUTEAFD_EXL3_GEOMETRY_CAPACITY_LIST 5504 8256)
    list(REMOVE_DUPLICATES CUTEAFD_EXL3_GEOMETRY_CAPACITY_LIST)
  endif()
  list(JOIN CUTEAFD_EXL3_GEOMETRY_CAPACITY_LIST "," CUTEAFD_EXL3_GEOMETRY_CAPACITIES_ARG)
  string(JOIN "|" CUTEAFD_EXL3_CONFIG_KEY "geometry=${CUTEAFD_EXL3_GEOMETRY}" "role=${CUTEAFD_EXL3_ROLE}"
    "layouts=${CUTEAFD_EXL3_GEOMETRY_REQUIRE}" "capacities=${CUTEAFD_EXL3_GEOMETRY_CAPACITY_LIST}"
    "tiers=${CUTEAFD_EXL3_FAMILY_TIERS}" "compact=${CUTEAFD_EXL3_COMPACT_ARGS}"
    "recipe=${CUTEAFD_EXL3_RECIPE_ENVS}" "tiles=${CUTEAFD_EXL3_TILES}")
  if(CUTEAFD_EXL3_CODEBOOK_SUFFIX STREQUAL "-mul1")
    string(APPEND CUTEAFD_EXL3_CONFIG_KEY "|codebook=mul1")
  endif()
  file(GENERATE OUTPUT "${CUTEAFD_EXL3_CONFIG_STAMP}" CONTENT "${CUTEAFD_EXL3_CONFIG_KEY}\n")
  add_custom_command(
    OUTPUT "${CUTEAFD_EXL3_PACKAGE}/manifest.json"
    COMMAND ${CUTEAFD_SPARKINFER_VERIFY_COMMAND}
    COMMAND "${CMAKE_COMMAND}" -E env ${CUTEAFD_SPARKINFER_PYTHON_ENV}
      ${CUTEAFD_EXPORT_LAUNCHER} "${Python3_EXECUTABLE}" "${CUTEAFD_EXL3_TOOL}" build
      --role "${CUTEAFD_EXL3_ROLE}" --geometry "${CUTEAFD_EXL3_GEOMETRY}"
      --capacities "${CUTEAFD_EXL3_GEOMETRY_CAPACITIES_ARG}"
      --bits ${CUTEAFD_EXL3_FAMILY_TIERS} ${CUTEAFD_EXL3_CODEBOOK_ARGS}
      --require-layout "${CUTEAFD_EXL3_GEOMETRY_REQUIRE}" ${CUTEAFD_EXL3_PROFILE_ARGS}
      ${CUTEAFD_EXL3_COMPACT_ARGS} ${CUTEAFD_EXL3_TILE_ARGS}
      --decode-schedule "$ENV{CUTEAFD_EXL3_DECODE_SCHEDULE}"
      --decode-occupancy "$ENV{CUTEAFD_EXL3_DECODE_OCCUPANCY}"
      --ws-input-stages "$ENV{CUTEAFD_EXL3_WS_INPUT_STAGES}"
      --route-blocks "$ENV{CUTEAFD_EXL3_ROUTE_BLOCKS}"
      --build-dir "${CMAKE_CURRENT_BINARY_DIR}/exl3_exports/${CUTEAFD_EXL3_GEOMETRY}-k${CUTEAFD_EXL3_FAMILY_TAG}${CUTEAFD_EXL3_CODEBOOK_SUFFIX}"
      --output "${CUTEAFD_EXL3_PACKAGE}"
      --cxx "${CMAKE_CXX_COMPILER}" --cuda-include "${CUTEAFD_EXL3_CUDA_INCLUDE}"
      --cuda-libdir "$<TARGET_FILE_DIR:CUDA::cudart>"
      --cuda-driver "$<TARGET_FILE:CUDA::cuda_driver>"
      --runtime "${CUTEAFD_B12X_AOT_RUNTIME_LIBRARY}"
    DEPENDS "${CUTEAFD_EXL3_TOOL}" "${CUTEAFD_EXL3_CONFIG_STAMP}"
      "${CMAKE_CURRENT_SOURCE_DIR}/../scripts/build/spark-package-ranges.json"
      "${CMAKE_CURRENT_SOURCE_DIR}/../python/tools/lib/spark_packages.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/../python/tools/lib/_export_jobs.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/../python/tools/aot/export_b12x_exl3_aot.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/../python/tools/aot/export_b12x_exl3_routes_aot.py"
      ${CUTEAFD_SPARKINFER_PROVENANCE_INPUTS} ${CUTEAFD_SPARKINFER_EXPORT_INPUTS}
    COMMENT "Building ${CUTEAFD_EXL3_GEOMETRY} EXL3 modules and verified runtime package (tiers ${CUTEAFD_EXL3_FAMILY_TIERS})"
    VERBATIM
  )
  list(APPEND CUTEAFD_EXL3_FAMILY_MANIFESTS "${CUTEAFD_EXL3_PACKAGE}/manifest.json")
endforeach()
add_custom_target(cuteafd_exl3_export DEPENDS ${CUTEAFD_EXL3_FAMILY_MANIFESTS})
add_dependencies(cuteafd_exl3_export cuteafd_verify_sparkinfer_source)
