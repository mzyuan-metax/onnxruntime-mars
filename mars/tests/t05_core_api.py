#!/usr/bin/env python3
"""T05 core Python API sampling surface.

Denominator statement: ORT's full Python API surface is thousands of items
and is NOT this project's delivery surface. This project's delivery surface
= HPCC contract surface (t02/t03/t06) + the core Python API subset below --
the APIs used by the validation path plus a bounded availability sample of
the 1.12 Python surface. Items whose attribute is absent in upstream 1.12
are recorded as SKIP (upstream API-surface fact, not a port gap); items
present must work.

Sampled: module-level (get_device / logger / seed / telemetry),
SessionOptions (optimization level / execution mode / threads / memory /
logging / config entries / optimized model export / deterministic compute /
profiling), InferenceSession (run / IO meta / model meta / session options /
set_providers / fallback toggles / overridable initializers), IoBinding
(CPU-tensor round trip on the HPCC EP).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (HPCC_EP, DEVICE_ID, check, finish, info, skip,  # noqa: E402
                    gen_add, make_session, tmpfile)


def has(obj, *names):
    return all(hasattr(obj, n) for n in names)


def prop_item(sess_opts_factory, name, setter):
    """Property assignment probe: SKIP when absent upstream, else must work."""
    def probe():
        so = sess_opts_factory()
        if not has(so, name):
            skip(f"SessionOptions.{name}", "absent in upstream 1.12 API")
            return
        try:
            setter(so)
            check(f"SessionOptions.{name}", True)
        except Exception as e:  # noqa: BLE001
            check(f"SessionOptions.{name}", False, repr(e)[:160])
    return probe


def main():
    import onnxruntime as ort

    model = gen_add()
    feeds = {"A": np.ones((1, 4), np.float32), "B": np.full((1, 4), 2.0, np.float32)}
    SO = ort.SessionOptions

    # ---- module level ----
    try:
        check("ort.get_device()", True, ort.get_device())
    except Exception as e:  # noqa: BLE001
        check("ort.get_device()", False, repr(e)[:120])
    for fn_name in ("set_default_logger_severity", "set_default_logger_verbosity",
                    "set_seed", "disable_telemetry_events", "enable_telemetry_events"):
        fn = getattr(ort, fn_name, None)
        if fn is None:
            skip(f"ort.{fn_name}", "absent in upstream 1.12 API")
            continue
        try:
            if fn_name == "set_default_logger_severity":
                fn(3)
            elif fn_name == "set_default_logger_verbosity":
                fn(2)
            elif fn_name == "set_seed":
                fn(0)
            else:
                fn()
            check(f"ort.{fn_name}()", True)
        except Exception as e:  # noqa: BLE001
            check(f"ort.{fn_name}()", False, repr(e)[:160])

    # ---- SessionOptions surface ----
    prop_item(SO, "graph_optimization_level",
              lambda so: setattr(so, "graph_optimization_level",
                                 ort.GraphOptimizationLevel.ORT_ENABLE_ALL))
    prop_item(SO, "execution_mode",
              lambda so: setattr(so, "execution_mode", ort.ExecutionMode.ORT_SEQUENTIAL))
    prop_item(SO, "execution_order",
              lambda so: setattr(so, "execution_order", ort.ExecutionOrder.ORT_DEFAULT))
    prop_item(SO, "intra_op_num_threads", lambda so: setattr(so, "intra_op_num_threads", 2))
    prop_item(SO, "inter_op_num_threads", lambda so: setattr(so, "inter_op_num_threads", 1))
    prop_item(SO, "enable_mem_pattern", lambda so: setattr(so, "enable_mem_pattern", False))
    prop_item(SO, "enable_mem_reuse", lambda so: setattr(so, "enable_mem_reuse", True))
    prop_item(SO, "enable_cpu_mem_arena", lambda so: setattr(so, "enable_cpu_mem_arena", True))
    prop_item(SO, "log_severity_level", lambda so: setattr(so, "log_severity_level", 3))
    prop_item(SO, "log_verbosity_level", lambda so: setattr(so, "log_verbosity_level", 0))
    prop_item(SO, "use_deterministic_compute",
              lambda so: setattr(so, "use_deterministic_compute", True))

    def cfg_probe():
        so = SO()
        if not has(so, "add_session_config_entry"):
            skip("SessionOptions.add_session_config_entry", "absent in upstream 1.12 API")
            return
        try:
            so.add_session_config_entry("test.key", "test.value")
            got = so.get_session_config_entry("test.key")
            check("SessionOptions config entry round-trip", got == "test.value", str(got))
        except Exception as e:  # noqa: BLE001
            check("SessionOptions config entry round-trip", False, repr(e)[:160])
    cfg_probe()

    def optimized_model_probe():
        so = SO()
        if not has(so, "optimized_model_filepath"):
            skip("SessionOptions.optimized_model_filepath", "absent in upstream 1.12 API")
            return
        out_path = tmpfile("optimized_model.onnx")
        try:
            so.optimized_model_filepath = out_path
            sess = ort.InferenceSession(model, sess_options=so,
                                        providers=[HPCC_EP],
                                        provider_options=[{"device_id": DEVICE_ID}])
            sess.run(None, feeds)
            check("optimized model export + run", os.path.exists(out_path)
                  and os.path.getsize(out_path) > 0, out_path)
        except Exception as e:  # noqa: BLE001
            check("optimized model export + run", False, repr(e)[:160])
    optimized_model_probe()

    def profiling_probe():
        so = SO()
        if not has(so, "enable_profiling"):
            skip("SessionOptions profiling", "absent in upstream 1.12 API")
            return
        prefix = tmpfile("profile")
        try:
            so.enable_profiling = True
            so.profile_file_prefix = prefix
            sess = ort.InferenceSession(model, sess_options=so, providers=["CPUExecutionProvider"])
            sess.run(None, feeds)
            sess.end_profiling()
            files = [f for f in os.listdir(os.path.dirname(prefix))
                     if f.startswith(os.path.basename(prefix))]
            check("profiling enable + run + end", bool(files), str(files)[:120])
        except Exception as e:  # noqa: BLE001
            check("profiling enable + run + end", False, repr(e)[:160])
    profiling_probe()

    # ---- InferenceSession surface ----
    try:
        sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
        ins, outs = sess.get_inputs(), sess.get_outputs()
        check("get_inputs/get_outputs meta",
              len(ins) == 2 and len(outs) == 1
              and ins[0].name in ("A", "B") and outs[0].shape == [1, 4],
              f"inputs={[i.name for i in ins]} outputs={[o.shape for o in outs]}")
        meta = sess.get_modelmeta()
        check("get_modelmeta()", meta is not None and hasattr(meta, "graph_name"),
              type(meta).__name__)
        check("get_session_options()", isinstance(sess.get_session_options(), SO))
    except Exception as e:  # noqa: BLE001
        check("InferenceSession meta surface", False, repr(e)[:160])

    def set_providers_probe():
        sess = make_session(model)  # HPCC EP session
        if not hasattr(sess, "set_providers"):
            skip("InferenceSession.set_providers", "absent in upstream 1.12 API")
            return
        try:
            sess.set_providers(["CPUExecutionProvider"])
            out = sess.run(None, feeds)[0]
            check("set_providers(CPU) + run", out.shape == (1, 4))
        except Exception as e:  # noqa: BLE001
            check("set_providers(CPU) + run", False, repr(e)[:160])
    set_providers_probe()

    def fallback_probe():
        sess = make_session(model)
        if not has(sess, "enable_fallback", "disable_fallback"):
            skip("InferenceSession fallback toggles", "absent in upstream 1.12 API")
            return
        try:
            sess.disable_fallback()
            sess.enable_fallback()
            out = sess.run(None, feeds)[0]
            check("fallback disable/enable toggles + run", out.shape == (1, 4))
        except Exception as e:  # noqa: BLE001
            check("fallback disable/enable toggles + run", False, repr(e)[:160])
    fallback_probe()

    def overridable_probe():
        sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
        if not hasattr(sess, "get_overridable_initializers"):
            skip("InferenceSession.get_overridable_initializers",
                 "absent in upstream 1.12 API")
            return
        try:
            vals = sess.get_overridable_initializers()
            check("get_overridable_initializers()", isinstance(vals, (list, tuple)),
                  str(type(vals).__name__))
        except Exception as e:  # noqa: BLE001
            check("get_overridable_initializers()", False, repr(e)[:160])
    overridable_probe()

    # ---- IoBinding (CPU tensors, HPCC EP) ----
    try:
        sess = make_session(model)
        io = sess.io_binding()
        if not has(io, "bind_cpu_input", "bind_output", "copy_outputs_to_cpu"):
            skip("IoBinding CPU round trip", "binding API absent in upstream 1.12")
        else:
            io.bind_cpu_input("A", feeds["A"])
            io.bind_cpu_input("B", feeds["B"])
            io.bind_output("C")
            sess.run_with_iobinding(io)
            out = io.copy_outputs_to_cpu()[0]
            mad = float(np.max(np.abs(out - (feeds["A"] + feeds["B"]))))
            check("IoBinding CPU round trip on HPCC EP", mad == 0.0,
                  f"max_abs_diff={mad:.3e}")
    except Exception as e:  # noqa: BLE001
        check("IoBinding CPU round trip on HPCC EP", False, repr(e)[:160])

    finish("t05_core_api")


if __name__ == "__main__":
    main()
