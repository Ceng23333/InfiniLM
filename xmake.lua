add_defines("UINT_MAX=4294967295")
-- Prefer pip/system pybind11 to avoid xmake-repo network fetches in offline containers.
-- Note: xmake sandbox has no pcall(); set PYBIND11_INCLUDE in the environment.
local SCRIPT_ROOT = os.scriptdir()
local PYBIND11_INCLUDE = os.getenv("PYBIND11_INCLUDE")
if PYBIND11_INCLUDE and not os.isfile(PYBIND11_INCLUDE .. "/pybind11/pybind11.h") then
    PYBIND11_INCLUDE = nil
end
if not PYBIND11_INCLUDE or PYBIND11_INCLUDE == "" then
    local seed_dirs = os.dirs(
        "/root/zenghua/workspace/*/.xmake_seed/packages/p/pybind11/*/*/include")
    if seed_dirs and #seed_dirs > 0 then
        PYBIND11_INCLUDE = seed_dirs[#seed_dirs]
    end
end

local INFINI_ROOT = os.getenv("INFINI_ROOT")
if not INFINI_ROOT or INFINI_ROOT == "" then
    local campaign_root = path.absolute(SCRIPT_ROOT .. "/../../../..")
    if os.isfile(campaign_root .. "/prefix-mars/include/infini/rt.h") then
        INFINI_ROOT = campaign_root .. "/prefix-mars"
    else
        INFINI_ROOT = os.getenv(is_host("windows") and "HOMEPATH" or "HOME") .. "/.infini"
    end
end
local CUDA_ROOT = os.getenv("CUDA_HOME") or os.getenv("CUDA_PATH") or "/usr/local/cuda"
local NEUWARE_ROOT = os.getenv("NEUWARE_HOME") or "/usr/local/neuware"
local ASCEND_ROOT = os.getenv("ASCEND_HOME_PATH") or os.getenv("ASCEND_TOOLKIT_HOME") or os.getenv("ASCEND_HOME") or "/usr/local/Ascend/ascend-toolkit/latest"
local MUSA_ROOT =
    os.getenv("MUSA_ROOT")
    or os.getenv("MUSA_HOME")
    or os.getenv("MUSA_PATH")
    or "/usr/local/musa"
local OPERATOR_CALLS_HEADER = INFINI_ROOT .. "/include/infini/operator_call_instantiations.h"

local HPCC_PATH = os.getenv("HPCC_PATH") or "/opt/hpcc"
local MARS_SDK_PRESENT = os.getenv("HPCC_PATH") or os.isdir(HPCC_PATH .. "/include")
-- Prefer local climits shim ahead of stock HPCC headers.
if os.isdir("/workspace/hpcc-shim") then
    add_includedirs("/workspace/hpcc-shim")
end
if os.isdir(HPCC_PATH .. "/include") then
    add_includedirs(HPCC_PATH .. "/include")
end
if os.isdir(HPCC_PATH .. "/include/hcr") then
    add_includedirs(HPCC_PATH .. "/include/hcr")
end
if os.isdir(HPCC_PATH .. "/include/common") then
    add_includedirs(HPCC_PATH .. "/include/common")
end
if os.isdir(HPCC_PATH .. "/tools/cu-bridge/include") then
    add_includedirs(HPCC_PATH .. "/tools/cu-bridge/include")
end

set_toolchains("gcc")

-- A mode name alone does not enable compiler optimization in xmake.
add_rules("mode.debug", "mode.release", "mode.releasedbg")


-- Fallback when xmake python plugin / network repos are unavailable.
rule("python.module")
    on_config(function (target)
        target:set("kind", "shared")
        target:set("prefixname", "")
        local suffix = try {
            function ()
                return os.iorunv(os.getenv("PYTHON") or "python3", {
                    "-c", "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX') or '')"
                }):trim()
            end
        }
        if suffix and suffix ~= "" and suffix ~= "None" then
            target:set("extension", suffix)
        end
    end)
rule_end()

option("cxx11-abi")
    set_default(nil)
    set_showmenu(true)
    set_description("Set _GLIBCXX_USE_CXX11_ABI to match PyTorch and the installed Infini stack")
    set_values("0", "1")
option_end()

local cxx11_abi = os.getenv("INFINILM_CXX11_ABI") or get_config("cxx11-abi")
if cxx11_abi and cxx11_abi ~= "" then
    if cxx11_abi ~= "0" and cxx11_abi ~= "1" then
        raise("INFINILM_CXX11_ABI must be 0 or 1")
    end
    add_defines("_GLIBCXX_USE_CXX11_ABI=" .. cxx11_abi)
end

-- Add spdlog from this checkout, falling back to its Git worktree parent.
local PARENT_CHECKOUT = path.absolute(SCRIPT_ROOT .. "/../../..")
if os.isdir(SCRIPT_ROOT .. "/third_party/spdlog/include") then
    add_includedirs(SCRIPT_ROOT .. "/third_party/spdlog/include")
else
    add_includedirs(PARENT_CHECKOUT .. "/third_party/spdlog/include")
end
if os.isdir(SCRIPT_ROOT .. "/third_party/json/single_include") then
    add_includedirs(SCRIPT_ROOT .. "/third_party/json/single_include")
else
    add_includedirs(PARENT_CHECKOUT .. "/third_party/json/single_include")
end
if os.isdir(CUDA_ROOT .. "/include") then
    add_includedirs(CUDA_ROOT .. "/include")
end
if os.isdir(NEUWARE_ROOT .. "/include") then
    add_includedirs(NEUWARE_ROOT .. "/include")
    add_linkdirs(NEUWARE_ROOT .. "/lib64")
end
if os.isdir(ASCEND_ROOT .. "/include") then
    add_includedirs(ASCEND_ROOT .. "/include")
    add_linkdirs(ASCEND_ROOT .. "/lib64")
end
if os.isdir(MUSA_ROOT .. "/include") then
    add_includedirs(MUSA_ROOT .. "/include")
    add_linkdirs(MUSA_ROOT .. "/lib", MUSA_ROOT .. "/lib64")
end

local QY_SDK_PRESENT = os.getenv("QY_ROOT") or os.getenv("QY_HOME") or os.getenv("QY_PATH")
    or os.isdir("/usr/local/denglin/sdk") or os.isdir("/usr/local/dlgpu/sdk")
local MARS_ATEN_EXPERIMENT = os.getenv("ENABLE_MARS_ATEN") == "1"

target("infinicore_runtime")
    set_default(false)
    set_kind("shared")
    set_languages("cxx17")
    add_defines("ENABLE_INFINIOPS_API", "USE_INFINIRT_GRAPH")
    -- Denglin QY: CUDA-compatible streams + ATen bridge for `_dl_C` MoE.
    if QY_SDK_PRESENT then
        add_defines("ENABLE_QY_API")
    end
    if QY_SDK_PRESENT or MARS_ATEN_EXPERIMENT then
        add_defines("ENABLE_ATEN")
    end
    if MARS_ATEN_EXPERIMENT then
        add_defines("USE_HPCC")
        add_defines("INT_MIN=(-2147483647 - 1)")
        add_cxflags("-include infinicore/mars_compat.hpp", {force = true})
    end
    if MARS_SDK_PRESENT and not QY_SDK_PRESENT then
        -- Mars/HPCC: do not enable ENABLE_ATEN (Torch+cu-bridge asserts).
        add_defines("ENABLE_MARS_API")
        add_cxflags("-include csrc/infinicore/include/infinicore/mars_compat.hpp")
        -- -O2/-O3 still risk InfiniOps empty primary-template inlining and
        -- pybind InferEngine ctor mismatch on Mars after full reconfig; keep
        -- -O0 for serve-stable linkage. Promo turn3 observed startup failure
        -- under -O2 → reverted.
        set_optimize("none")
        add_cxflags("-O0", {force = true})
        if not MARS_ATEN_EXPERIMENT then
            remove_files("csrc/infinicore/src/adaptor/aten_adaptor.cc")
            remove_files("csrc/infinicore/src/ops/*/*_aten.cc")
        else
            remove_files("csrc/infinicore/src/ops/rope/rope_aten.cc")
            remove_files("csrc/infinicore/src/ops/moe_align/moe_align_aten.cc")
            remove_files("csrc/infinicore/src/ops/moe_topk_sigmoid/moe_topk_sigmoid_aten.cc")
            remove_files("csrc/infinicore/src/ops/mul_scalar/mul_scalar_aten.cc")
            remove_files("csrc/infinicore/src/ops/causal_softmax/causal_softmax_aten.cc")
        end
    end

    if not is_plat("windows") then
        add_cxflags("-fPIC")
    end

    add_includedirs("csrc/infinicore/include", { public = true })
    add_includedirs("csrc/infinicore/src")
    add_includedirs("csrc/infinicore/utils")
    add_includedirs(INFINI_ROOT .. "/include", { public = true })
    add_includedirs(INFINI_ROOT .. "/include/infiniccl", { public = true })

    add_linkdirs(INFINI_ROOT .. "/lib", INFINI_ROOT .. "/lib64", { public = true })
    if is_plat("linux") then
        add_rpathdirs("$ORIGIN")
    elseif is_plat("macosx") then
        add_rpathdirs("@loader_path")
    end
    add_links("infiniops", "infiniccl", "infinirt", { public = true })
    -- MetaX-only helper; skip on Mars/HPCC hosts.
    if not MARS_SDK_PRESENT or os.getenv("MACA_PATH") then
        add_links("infinilm_metax_extra", { public = true })
    end

    add_files("csrc/infinicore/src/*.cc")
    add_files("csrc/infinicore/src/adaptor/*.cc")
    add_files("csrc/infinicore/src/context/*.cc")
    add_files("csrc/infinicore/src/context/*/*.cc")
    add_files("csrc/infinicore/src/graph/*.cc")
    add_files("csrc/infinicore/src/nn/*.cc")
    add_files("csrc/infinicore/src/ops/*/*.cc")
    add_files("csrc/infinicore/src/ops/deepseek_v4_mars_stubs.cpp")
    add_files("csrc/infinicore/src/ops/deepseek_v4*/**.cc")
    add_files("csrc/infinicore/src/deepseek_v4_ops/**.cc")
    if MARS_SDK_PRESENT and not QY_SDK_PRESENT then
        add_files("csrc/infinicore/src/deepseek_v4_ops/**.cu")
        add_files("csrc/infinicore/src/ops/**.cu")
    end
    add_files("csrc/infinicore/src/ops/dequant/*/*.cc")
    add_files("csrc/infinicore/src/ops/quant/*/*.cc")
    add_files("csrc/infinicore/src/tensor/*.cc")
    add_files("csrc/infinicore/utils/*.cc")

    remove_files("csrc/infinicore/src/ops/*/*_cpu.cc")
    remove_files("csrc/infinicore/src/ops/*/*_flashattn.cc")
    remove_files("csrc/infinicore/src/ops/*/*_hygon.cc")
    remove_files("csrc/infinicore/src/ops/*/*_moore.cc")
    -- R5 (2026-12-04, pod-219 hunt): the stale tj-234-design Mars impl registers SparseDecodeFwd for kMars with
    -- override_existing=true and races the validated hygon/Mars bridge for the dispatcher slot (winner = link order).
    -- A from-scratch rebuild linked it last -> pybind cast error + crash at the first forward. Keep it out of the build.
    remove_files("csrc/infinicore/src/deepseek_v4_ops/flash_mla/sparse_decode_fwd/sparse_decode_fwd_mars.cc")
    if MARS_SDK_PRESENT and not os.getenv("MACA_PATH") then
        remove_files("csrc/infinicore/src/ops/*/*_metax.cc")
        remove_files("csrc/infinicore/src/ops/*/*_metax.maca")
    end

    on_load(function (target)
        if MARS_SDK_PRESENT and not QY_SDK_PRESENT then
            if os.isdir("/workspace/hpcc-shim") then
                target:add("includedirs", "/workspace/hpcc-shim", { public = true })
            end
            if os.isdir(HPCC_PATH .. "/include") then
                target:add("includedirs", HPCC_PATH .. "/include", { public = true })
            end
            if os.isdir(HPCC_PATH .. "/include/hcr") then
                target:add("includedirs", HPCC_PATH .. "/include/hcr", { public = true })
            end
            if MARS_ATEN_EXPERIMENT and os.isdir(HPCC_PATH .. "/include/hcsparse") then
                target:add("includedirs", HPCC_PATH .. "/include/hcsparse", { public = true })
            end
            if MARS_ATEN_EXPERIMENT then
                for _, include_dir in ipairs(os.dirs(HPCC_PATH .. "/include/*")) do
                    if not include_dir:find("thrust", 1, true) and not os.isfile(include_dir .. "/limits.h") then target:add("includedirs", include_dir, { public = true }) end
                end
            end
            if os.isdir(HPCC_PATH .. "/include/common") then
                target:add("includedirs", HPCC_PATH .. "/include/common", { public = true })
            end
            if os.isdir(HPCC_PATH .. "/tools/cu-bridge/include") then
                target:add("includedirs", HPCC_PATH .. "/tools/cu-bridge/include", { public = true })
            end
            if os.isdir(HPCC_PATH .. "/lib") then
                target:add("linkdirs", HPCC_PATH .. "/lib", { public = true })
            end
        end
        if QY_SDK_PRESENT or MARS_ATEN_EXPERIMENT then
            local python = os.getenv("PYTHON") or "python3"
            local torch_dir = try {
                function ()
                    return os.iorunv(python, {"-c", "import torch, os; print(os.path.dirname(torch.__file__))"}):trim()
                end
            }
            if torch_dir and torch_dir ~= "" then
                target:add("includedirs",
                    path.join(torch_dir, "include"),
                    path.join(torch_dir, "include/torch/csrc/api/include"),
                    { public = true })
                target:add("linkdirs", path.join(torch_dir, "lib"), { public = true })
                target:add("rpathdirs", path.join(torch_dir, "lib"))
                target:add("links",
                    "torch", "torch_cpu", "torch_cuda", "torch_python",
                    "c10", "c10_cuda",
                    { public = true })
            end
            local python_include = os.getenv("PYTHON_INCLUDE_DIR")
            if python_include and python_include ~= "" then
                target:add("includedirs", python_include, { public = true })
            end
            local qy_root = os.getenv("QY_ROOT") or os.getenv("QY_HOME") or os.getenv("QY_PATH")
            if (not qy_root or qy_root == "") and os.isdir("/usr/local/dlgpu/sdk") then
                qy_root = "/usr/local/dlgpu"
            end
            if (not qy_root or qy_root == "") and os.isdir("/usr/local/denglin/sdk") then
                qy_root = "/usr/local/denglin"
            end
            if qy_root and os.isdir(qy_root .. "/sdk/include") then
                target:add("includedirs", qy_root .. "/sdk/include", { public = true })
                target:add("linkdirs", qy_root .. "/sdk/lib", { public = true })
                target:add("links", "curt", { public = true })
            end
        end

        if not os.isfile(OPERATOR_CALLS_HEADER) then
            return
        end
        local operator_calls = io.readfile(OPERATOR_CALLS_HEADER)
        for _, sourcefile in ipairs(os.files("csrc/infinicore/src/ops/*/*_infiniops.cc")) do
            local source = io.readfile(sourcefile)
            local missing_call = false
            for operator_name in source:gmatch('#include%s+"base/([^"]+)%.h"') do
                if not operator_calls:find('base/' .. operator_name .. '.h', 1, true) then
                    missing_call = true
                    break
                end
            end
            if not missing_call then
                for operator_type in source:gmatch("infini::ops::([%w_]+)::Call") do
                    local operator_instantiation =
                        "Operator<::infini::ops::" .. operator_type .. ">"
                    if not operator_calls:find(operator_instantiation, 1, true) then
                        missing_call = true
                        break
                    end
                end
            end
            if missing_call then
                target:remove("files", sourcefile)
            end
        end
    end)

    set_installdir("python/infinicore")
target_end()

local PYTHON_INCLUDE_DIR = os.getenv("PYTHON_INCLUDE_DIR")
if PYTHON_INCLUDE_DIR and not os.isfile(PYTHON_INCLUDE_DIR .. "/Python.h") then
    PYTHON_INCLUDE_DIR = nil
end
if not PYTHON_INCLUDE_DIR or PYTHON_INCLUDE_DIR == "" then
    PYTHON_INCLUDE_DIR = "/opt/conda/include/python3.10"
end
if not os.isfile(PYTHON_INCLUDE_DIR .. "/Python.h") then
    local home = os.getenv("HOME") or "/root"
    local miniconda_python = home .. "/miniconda3/include/python3.13"
    if os.isfile(miniconda_python .. "/Python.h") then
        PYTHON_INCLUDE_DIR = miniconda_python
    end
end

target("_infinicore")
    if PYBIND11_INCLUDE and PYBIND11_INCLUDE ~= "" then
        add_includedirs(PYBIND11_INCLUDE)
    else
        add_packages("pybind11")
    end
    if PYTHON_INCLUDE_DIR and PYTHON_INCLUDE_DIR ~= "" then
        add_includedirs(PYTHON_INCLUDE_DIR)
    end
    set_default(false)
    add_rules("python.module", { soabi = true })
    set_languages("cxx17")
    set_kind("shared")

    add_deps("infinicore_runtime")

    if is_plat("linux") then
        add_rpathdirs("$ORIGIN")
    elseif is_plat("macosx") then
        add_rpathdirs("@loader_path")
    end

    add_includedirs("csrc/infinicore/include")
    add_includedirs("csrc/infinicore/src")
    add_includedirs("csrc/infinicore/utils")
    add_includedirs(INFINI_ROOT .. "/include")

    add_files("csrc/infinicore/src/pybind11/infinicore.cc")
    add_files("csrc/infinicore/src/pybind11/from_list.cc")

    set_installdir("python/infinicore")
target_end()

target("_infinilm")
    if PYBIND11_INCLUDE and PYBIND11_INCLUDE ~= "" then
        add_includedirs(PYBIND11_INCLUDE)
    else
        add_packages("pybind11")
    end
    if PYTHON_INCLUDE_DIR and PYTHON_INCLUDE_DIR ~= "" then
        add_includedirs(PYTHON_INCLUDE_DIR)
    end
    set_default(false)
    add_rules("python.module", { soabi = true })
    set_languages("cxx17")
    set_kind("shared")

    add_deps("infinicore_runtime")

    if is_plat("linux") then
        add_rpathdirs("$ORIGIN/../../infinicore/lib")
    elseif is_plat("macosx") then
        add_rpathdirs("@loader_path/../../infinicore/lib")
    end

    add_includedirs("csrc/infinicore/include")
    add_includedirs(INFINI_ROOT .. "/include")
    add_includedirs(INFINI_ROOT .. "/include/infiniccl")
    if os.getenv("ENABLE_MARS_ATEN") == "1" then
        add_defines("USE_HPCC")
        add_defines("INT_MIN=(-2147483647 - 1)")
        add_cxflags("-include infinicore/mars_compat.hpp", {force = true})
    end

    add_files("csrc/**.cpp|infinicore/**.cpp|models/**.cpp")
    add_files("csrc/**.cc|infinicore/**.cc|models/**.cc")
    add_files("csrc/models/*.cpp")
    add_files("csrc/models/baichuan/*.cpp")
    add_files("csrc/models/chatglm/*.cpp")
    add_files("csrc/models/deepseek_v4/*.cpp")
    add_files("csrc/models/deepseek_v4/flash_mla/*.cpp")
    add_files("csrc/models/deepseek_v4/moe_backends/*.cpp")
    add_files("csrc/models/fm9g/*.cpp")
    add_files("csrc/models/glm4/*.cpp")
    add_files("csrc/models/internlm3/*.cpp")
    add_files("csrc/models/llama/*.cpp")
    add_files("csrc/models/minicpm4/*.cpp")
    add_files("csrc/models/minicpm5_moe/*.cpp")
    add_files("csrc/models/minicpm_eagle/*.cpp")
    add_files("csrc/models/qwen2/*.cpp")
    add_files("csrc/models/qwen3/*.cpp")
    add_files("csrc/models/qwen3_5/*.cpp")
    add_files("csrc/models/qwen3_5_moe/*.cpp")
    add_files("csrc/models/qwen3_next/*.cpp")

    set_installdir("python/infinilm")
target_end()
