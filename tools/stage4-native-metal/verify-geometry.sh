#!/bin/bash
# SPDX-License-Identifier: MIT
# Run on an Apple GPU Mac with the macOS 27 SDK. Pass the command that
# executes a shell string on the X1E, e.g. bash verify-geometry.sh ssh acer
# The default is a small daily core. --with mesh,tile adds related probes,
# and --all runs the full baseline. --candidate DRIVER LOADER, given first,
# tests a driver binary that is not installed. dev/nm.py suite passes it.
# X1E_GPU_LOCK names a lock file on the X1E for machines shared by several tests.
set -euo pipefail
# Every probe the suite knows. The other lists only select from this one.
all_probes=(geometry stage_input strides tessellation mesh tile counters icb copybuf gpuicb gpu_indexed gpu_bindings gpu_pipelines gpu_patches gpu_compute gpu_kernels group_sizes bf16_buffers simd_matrix mps_matrix visible_functions dynamic_libraries archives amplification depth_bounds barycentric interpolants multisample msaa_arrays sample_positions no_targets framebuffer_fetch raster_order mip_stores cubes bounds pairs mip_writes_threadgroup
            argument_buffers mutable_arguments large_arguments shader_results command_buffers
            bulk_copy astc_textures srgb packed video420 video422 bc3d edges lod query gather avatars
            mps_reduce mps_convolutions lenient math_intrinsics compiler_cases library_loading argument_table short_loops large_surface_reuse
            two_plane_formats memoryless framebuffer_fetch_order transient_sizes gl_compat
            metal3 linear_subrect list_restart srgb_resolve compute_texture_sync mip_chain_blur sampler_bias
            rate_map format_views transient_attachments backdrop_vibrancy surface_memory webkit_icb
            raytracing_core raytracing_trace raytracing_functions raytracing_shapes raytracing_mps raytracing_scene
            raytracing_objects compile_parallel compile_determinism reflection_identity barrier_limit
            depth_views depth_copies declared_writes surface_cache view_swizzle
            tile_passes tile_deferred tile_samples tile_slices random_passes random_targets
            scheduled_surfaces framebuffer_fetch_overlap discard_depth msaa_fences reuse_counters
            mip_layouts fresh_textures random_sync random_depth shader_loops fragment_scans simd_groups
            volume_layers resize_dispatch load_while_drawing indirect_pipelines fetch_schedule
            skin_cache skin_frames typed_rewrite typed_formats tile_lists large_memory specialize_async empty_draws small_textures object_lifetime library_memory draw_parameters partial_depth_clear window_passes)
core_probes=(geometry copybuf group_sizes argument_buffers srgb video420 avatars)
usage() {
    if [ "$#" -gt 0 ]; then echo "$1" >&2; fi
    echo 'usage: bash verify-geometry.sh [--candidate DRIVER LOADER] [--all | --with NAME[,NAME...]] ssh HOST' >&2
    echo "probes: ${all_probes[*]}" >&2
    exit 2
}
candidate=
loader=
if [ "${1:-}" = --candidate ]; then
    candidate=${2:-}
    loader=${3:-}
    if ! [ -f "$candidate" ] || ! [ -f "$loader" ]; then usage 'Candidate or loader not found'; fi
    candidate=$(cd "$(dirname "$candidate")" && pwd)/$(basename "$candidate")
    loader=$(cd "$(dirname "$loader")" && pwd)/$(basename "$loader")
    shift 3
fi
mode=core
wanted=" ${core_probes[*]} "
case "${1:-}" in
    --all)
        mode=all
        wanted=" ${all_probes[*]} "
        shift
        ;;
    --with)
        case "${2:-}" in
            ''|,*|*,|*,,*|*[!a-z0-9_,]*) usage "Malformed probe list: '${2:-}'" ;;
        esac
        for name in ${2//,/ }; do
            case " ${all_probes[*]} " in
                *" $name "*) wanted+="$name " ;;
                *) usage "Unknown probe: $name" ;;
            esac
        done
        mode="core with $2"
        shift 2
        ;;
esac
case "${1:-}" in
    '') usage ;;
    -*) usage "Unexpected option: $1" ;;
esac
# Selecting in suite order also removes duplicates.
probes=()
for probe in "${all_probes[@]}"; do
    case "$wanted" in *" $probe "*) probes+=("$probe") ;; esac
done
printf 'Mode: %s, %d of %d programs selected\n' "$mode" "${#probes[@]}" "${#all_probes[@]}"
here=$(cd "$(dirname "$0")" && pwd)
sources=${NM_PROBES:-$here/probes}
work=$(mktemp -d "${TMPDIR:-/tmp}/metal-geometry.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
cd "$work"
references=()
# The Apple GPU of this Mac runs only the programs that make a reference, and only if they or macOS have changed since the last
# time. X1E_REFERENCE=NAME[,NAME...] runs these as well, which checks a new or changed program itself. Never all of them.
kept=$here/../../build/stage4-native-metal/references
here_too=()
reference() {
    local probe=$1 name
    shift
    references+=("$@")
    key_of "$probe"
    for name in "$@"; do
        [ -f "$kept/$key/$name" ] || { here_too+=("$probe"); return; }
    done
    for name in "$@"; do cp "$kept/$key/$name" "$name"; done
}
key_of() { key=$1-$({ cat "$sources/$1.mm"; sw_vers -buildVersion; } | shasum -a 256 | cut -c1-16); }
compiles=()
for probe in "${probes[@]}"; do
    # Images written on the Apple GPU and compared on the X1E.
    case "$probe" in
        geometry|tessellation|video420|edges|lod|query|gather|avatars|raytracing_scene) reference "$probe" "$probe.bin" ;;
        astc_textures) reference "$probe" astc.bin hdr.bin etc.bin ;;
    esac
    flags=(-framework Foundation -framework Metal -framework IOSurface)
    for framework in CoreVideo MetalPerformanceShaders MetalPerformanceShadersGraph AppKit SceneKit CoreGraphics QuartzCore; do
        if grep -q "<$framework/" "$sources/$probe.mm"; then flags+=(-framework "$framework"); fi
    done
    flags+=(-Wno-deprecated-declarations)
    nice -n 15 xcrun clang++ -arch arm64 -std=c++20 -O2 -fobjc-arc "${flags[@]}" \
        "$sources/$probe.mm" -o "$probe" &
    compiles+=("$!")
    # Four compilers at a time.
    if [ "${#compiles[@]}" -ge 4 ]; then
        wait "${compiles[0]}"
        compiles=("${compiles[@]:1}")
    fi
done
for compile in "${compiles[@]}"; do wait "$compile"; done
extra=()
if [ -n "$candidate" ]; then
    cp "$candidate" candidate
    cp "$loader" loader.dylib
    extra=(candidate loader.dylib)
fi
cat > run <<'SCRIPT'
set -euo pipefail
total=0
# Hold the shared lock during each program only. A test that needs the GPU for
# itself waits at the turnstile and gets in between two programs.
gpu_lock() {
    [ -n "${X1E_GPU_LOCK:-}" ] || return 0
    exec 8>>"$HOME/$X1E_GPU_LOCK.turn" 9>>"$HOME/$X1E_GPU_LOCK"
    /usr/bin/perl -e 'alarm 1800; open T, ">&=8"; open L, ">&=9"; flock T, 2; flock L, 1 or exit 1'
    exec 8>&-
}
gpu_unlock() { [ -z "${X1E_GPU_LOCK:-}" ] || exec 9>&-; }
# Arguments are write or check, then the selected probes. run and run_cases
# skip the others, so the list of checks below needs no conditions for them.
programs=" ${*:2} "
launch=
[ "$1" = check ] || launch="bash ${X1E_MAC_GPU:?}"
if [ "$1" = check ] && [ -f candidate ]; then
    # The loader stops a program that would still use the installed driver.
    # Its shaders stay out of the cache, which only knows released revisions.
    export NM_CANDIDATE="$PWD/candidate" DYLD_INSERT_LIBRARIES="$PWD/loader.dylib"
    export NATIVE_METAL_DISABLE_DISK_CACHE=1 NATIVE_ADRENO_METAL_FORCE_PUBLISH=1
    echo 'Driver: candidate, not installed'
fi
selected() {
    case "$programs" in *" $1 "*) return 0 ;; esac
    return 1
}
run() {
    local probe=$1 minimum=$2 count
    shift 2
    selected "$probe" || return 0
    gpu_lock
    if ! $launch "./$probe" "$@" >"$probe.log" 2>&1; then
        cat "$probe.log" >&2
        return 1
    fi
    gpu_unlock
    printf '%s  ' "$probe"
    if [ "$probe" = geometry ]; then
        grep '^GPU ' geometry.log
        grep -E '^(maxTessellationFactor|supports(Tessellation|IndirectTessellation|ShaderBarycentricCoordinates|PullModelInterpolation|IndirectStageInRegion|DepthBoundsTesting|ArgumentBuffers(Tier2)?|Indirect(Writable)?Textures|Bfloat16Buffers|SIMDGroupMatrix|TextureCubeArray|TextureOutOfBoundsReads|TextureMultifetch|QueryTextureLOD|ShaderMinLODClamp|ReadWriteTextureCubeArguments|NonZeroTextureWriteLOD|WritableArrayOfTextures|RenderTextureWrites|DynamicControlPointCount|ProgrammableSamplePositions|ASTCHDRTextureCompression|FunctionPointers(FromRender)?|(Render)?DynamicLibraries|BinaryArchives|GFXIndirectCommandBuffers|CMPIndirectCommandBuffers|RasterOrderGroups|MSAA(Depth|Stencil)Resolve(Filter)?))=' geometry.log
        count=$(grep -c '^PASS ' geometry.log || true)
        printf 'geometry passes = %s\n' "$count"
    else
        tail -1 "$probe.log"
        count=$(awk '
            /^Passed [0-9]+ failed 0$/ {n=$2}
            /^[0-9]+ cases,? 0 fail(ed|ures)$/ {n=$1}
            /^failures=0\/[0-9]+$/ {split($0,a,"/"); n=a[2]}
            /^PASS [0-9]+ of [0-9]+$/ && $2 == $4 {n=$2}
            END {print n+0}
        ' "$probe.log")
    fi
    if (( count < minimum )); then
        echo "$probe ran only $count cases, expected at least $minimum" >&2
        return 1
    fi
    total=$((total+count))
}
# Programs that print a list of findings and tell the result by exit status
# count as one case.
run_status() {
    local probe=$1
    shift
    selected "$probe" || return 0
    gpu_lock
    if ! $launch "./$probe" "$@" >"$probe.log" 2>&1; then
        grep -vE '^(\[NM-V2 |objc\[)' "$probe.log" | tail -30 >&2
        echo "$probe failed" >&2
        return 1
    fi
    gpu_unlock
    printf '%s  passed\n' "$probe"
    total=$((total+1))
}
# Select only the resource cases by name. Avoid coupling to case numbers
# or running unrelated stress tests when new cases are inserted.
run_cases() {
    local probe=$1 name index
    shift
    selected "$probe" || return 0
    gpu_lock
    $launch "./$probe" --list >"$probe.cases"
    for name in "$@"; do
        index=$(awk -v name="$name" 'NF==2 && $2==name {print $1}' "$probe.cases")
        if ! [[ $index =~ ^[0-9]+$ ]] ||
           ! $launch "./$probe" --case "$index" >"$name.log" 2>&1 ||
           ! grep -qx "PASS $name" "$name.log"; then
            echo "Missing or failed case $probe $name" >&2
            if [ -f "$name.log" ]; then cat "$name.log" >&2; fi
            return 1
        fi
        total=$((total+1))
    done
    gpu_unlock
    printf '%s  %d resource cases passed\n' "$probe" "$#"
}
geometry_count=9
argument_count=16
if [ "$1" = check ]; then
    geometry_count=10
    argument_count=17
fi
run geometry "$geometry_count" "$1" geometry.bin
if [ "$1" = write ]; then
    ! selected geometry || grep -q '^GPU Apple' geometry.log || { echo 'Expected an Apple GPU for reference images' >&2; exit 1; }
else
    for capability in supportsTessellation supportsIndirectTessellation supportsIndirectStageInRegion \
                      supportsShaderBarycentricCoordinates supportsPullModelInterpolation supportsDepthBoundsTesting supportsArgumentBuffers \
                      supportsArgumentBuffersTier2 supportsIndirectTextures supportsIndirectWritableTextures supportsBfloat16Buffers supportsSIMDGroupMatrix \
                      supportsTextureCubeArray supportsTextureOutOfBoundsReads supportsTextureMultifetch supportsQueryTextureLOD supportsShaderMinLODClamp supportsReadWriteTextureCubeArguments supportsNonZeroTextureWriteLOD \
                      supportsWritableArrayOfTextures supportsRenderTextureWrites supportsDynamicControlPointCount \
                      supportsProgrammableSamplePositions supportsASTCHDRTextureCompression \
                      supportsFunctionPointers supportsFunctionPointersFromRender supportsDynamicLibraries supportsRenderDynamicLibraries supportsBinaryArchives supportsGFXIndirectCommandBuffers supportsCMPIndirectCommandBuffers supportsRasterOrderGroups \
                      supportsMSAADepthResolve supportsMSAADepthResolveFilter \
                      supportsMSAAStencilResolve supportsMSAAStencilResolveFilter; do
        grep -qx "$capability=1" geometry.log || { echo "Missing $capability" >&2; exit 1; }
    done
    grep -qx 'maxTessellationFactor=64' geometry.log || exit 1
fi
run stage_input 145
run strides 16
if [ "$1" = check ]; then
    run strides 8 --recorded
fi
run tessellation 93 "$1" tessellation.bin
if [ "$1" = check ]; then
    run mesh 31 limits
else
    run mesh 29
fi
if [ "$1" = check ]; then
    run tile 29 --nested-edits
else
    run tile 28
fi
if [ "$1" = check ]; then
    run counters 8 strict
else
    run counters 5
fi
run icb 100
run copybuf 84
run gpuicb 28
run gpu_indexed 32
run gpu_bindings 24
if [ "$1" = check ]; then
    run gpu_pipelines 40 --barriers
else
    run gpu_pipelines 32
fi
run gpu_patches 144
run gpu_compute 48
run gpu_kernels 48
run group_sizes 32
run bf16_buffers 20
run simd_matrix 192
run mps_matrix 24
run visible_functions 46
run dynamic_libraries 28
# The archive reader must run in a fresh process. In the extra Adreno pass,
# prohibit cold AIR compilation and disable both the usual disk cache and
# the optional dispatch-time workgroup specialization.
run archives 14 store programs
if [ "$1" = check ]; then
    NATIVE_METAL_AIR_CACHE_ONLY=1 NATIVE_METAL_DISABLE_DISK_CACHE=1 NATIVE_METAL_DISABLE_CS_TPG_SPEC=1 run archives 23 strict programs
fi
run archives 37 load programs
run amplification 116
# Use application defaults. Barycentric also verifies partial coverage.
if [ "$1" = check ]; then
    run depth_bounds 18
fi
run barycentric 109
run interpolants 41
run multisample 198
run msaa_arrays 56
run sample_positions 4
run no_targets 28
run framebuffer_fetch 72
if [ "$1" = check ]; then
    run raster_order 51 --extra
else
    run raster_order 45
fi
run multisample 198 --array-split
if [ "$1" = check ]; then
    run multisample 70 --array-combined
fi
run mip_stores 100
run cubes 96
run bounds 332
if [ "$1" = check ]; then
    run pairs 131
else
    run pairs 121 --apple
    if selected pairs; then
        grep '^Apple argument table edge differences' pairs.log
    fi
fi
run mip_writes_threadgroup 10
run argument_buffers "$argument_count"
run mutable_arguments 48
run large_arguments 8
if [ "$1" = check ]; then
    if selected argument_buffers; then
        grep -qx 'tier=2 maxSamplers=4095' argument_buffers.log
    fi
    run_cases shader_results nonuniform-argbuf-texture nonuniform-bound-texture-array nonuniform-sample \
              nonuniform-loop-exit-index nonuniform-texture-write argbuf-buffer-per-thread
    run_cases command_buffers argbuf-texture-array argbuf-handle-from-memory argbuf-gpuHandle
fi
NM_GPU_TIMESTAMPS=1 run bulk_copy 4
run astc_textures 112 "$1" astc.bin
run astc_textures 56 "$1" hdr.bin hdr
run astc_textures 40 "$1" etc.bin etc2
if [ "$1" = check ]; then
    run srgb 46 --x1e
else
    run srgb 27
fi
run packed 111
run video420 20 "$1" video420.bin
run video422 144
run bc3d 192
run edges 140 "$1" edges.bin
run lod 159 "$1" lod.bin
run query 216 "$1" query.bin
run gather 64 "$1" gather.bin
if [ "$1" = check ] && selected gather; then
    grep '^Cube corners 10944 components checked by CPU' gather.log
fi
for probe in mps_reduce mps_convolutions compiler_cases library_loading argument_table large_surface_reuse two_plane_formats memoryless \
             framebuffer_fetch_order transient_sizes rate_map format_views transient_attachments backdrop_vibrancy \
             surface_memory raytracing_core raytracing_trace raytracing_functions raytracing_shapes raytracing_mps \
             reflection_identity barrier_limit depth_views depth_copies declared_writes view_swizzle \
             tile_passes tile_deferred tile_samples tile_slices scheduled_surfaces \
             framebuffer_fetch_overlap; do
    run_status "$probe"
done
if [ "$1" = check ]; then
    # Apple misses the precision limits in four cases of math_intrinsics and
    # inverts partial OpenGL sample coverage differently.
    run_status math_intrinsics
    run_status lenient
    run_status gl_compat
    run_status short_loops
    run_status compile_parallel
    run_status compile_determinism
    run_status surface_cache
    run_status raytracing_objects
    # Checked against the CPU. They look for layouts, passes and shaders that only this driver has.
    for probe in discard_depth msaa_fences reuse_counters mip_layouts fresh_textures random_sync random_depth shader_loops \
                 fragment_scans volume_layers resize_dispatch load_while_drawing indirect_pipelines fetch_schedule \
                 skin_cache skin_frames typed_rewrite typed_formats tile_lists large_memory specialize_async empty_draws small_textures object_lifetime library_memory draw_parameters partial_depth_clear window_passes; do
        run_status "$probe"
    done
    for mode in --aliased --garbage --heap-views --heap-sync; do run_status mip_layouts "$mode"; done
    WS=1 run_status fetch_schedule 500 42    # as the window server draws
    # All eleven types take ten minutes.
    run_status simd_groups int4
    run_status simd_groups float
    # Reflections, shadows, curves and cut-outs against the Apple image.
    run_status raytracing_scene compare raytracing_scene.bin
else
    run_status raytracing_scene write raytracing_scene.bin
fi
if [ "$1" = check ]; then run metal3 57; else run metal3 49; fi
run webkit_icb 5
# Random passes against an exact CPU model. A failing seed is printed and can be run alone.
run_status random_passes 1000 300 debcskpmau
run_status random_targets 1 150
run linear_subrect 54
run list_restart 20
run srgb_resolve 24
run compute_texture_sync 560
run mip_chain_blur 9
if [ "$1" = check ]; then
    # Apple GPUs before Apple10 ignore the sampler's LOD bias.
    run sampler_bias 27
fi
run avatars 28 "$1" avatars.bin
if [ "$1" = check ] && selected avatars; then
    grep '^PASS _neutral ' avatars.log
fi
printf 'Passed %d cases (%s)\n' "$total" "$1"
SCRIPT
for probe in "${probes[@]}"; do
    case ",${X1E_REFERENCE:-}," in *",$probe,"*) case " ${here_too[*]-} " in *" $probe "*) ;; *) here_too+=("$probe") ;; esac ;; esac
done
if [ "${#here_too[@]}" -gt 0 ]; then
    echo "On this Mac: ${here_too[*]}"
    X1E_MAC_GPU=$here/dev/mac-gpu.sh X1E_GPU_LOCK= bash run write "${here_too[@]}"
    for probe in "${here_too[@]}"; do
        case "$probe" in
            geometry|tessellation|video420|edges|lod|query|gather|avatars|raytracing_scene) made=("$probe.bin") ;;
            astc_textures) made=(astc.bin hdr.bin etc.bin) ;;
            *) continue ;;
        esac
        key_of "$probe"
        mkdir -p "$kept/$key"
        cp "${made[@]}" "$kept/$key/"
    done
else
    echo 'On this Mac: nothing, the references are kept from before'
fi
COPYFILE_DISABLE=1 tar -cf - "${probes[@]}" run "${references[@]}" ${extra[@]+"${extra[@]}"} | gzip -1 |
    "$@" 'set -euo pipefail
        work=$(mktemp -d "${TMPDIR:-/tmp}/metal-check.XXXXXXXX")
        trap '\''rm -rf -- "$work"'\'' EXIT
        cd "$work"
        gzip -dc | tar -xf -
        export X1E_GPU_LOCK='"${X1E_GPU_LOCK:-}"'
        bash run check '"${probes[*]}"
