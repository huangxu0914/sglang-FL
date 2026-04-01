import os
import tempfile
import textwrap
import unittest
from contextlib import contextmanager
from unittest.mock import Mock, patch

from sglang.srt.oot_dispatch import (
    OpImpl,
    BackendImplKind,
    get_default_manager,
    get_policy_epoch,
    policy_context,
    reset_default_manager,
    reset_global_policy,
    resolve_op,
    set_global_policy,
    with_preference,
)
from sglang.srt.oot_dispatch.backends.flaggems.flaggems import FlagGemsBackend
from sglang.srt.oot_dispatch.backends.vendor.cuda.cuda import CudaBackend
from sglang.srt.oot_dispatch.policy import SelectionPolicy, get_policy
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler


@contextmanager
def temporary_env(**updates):
    original = {key: os.environ.get(key) for key in updates}
    try:
        for key, value in updates.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        reset_default_manager()
        reset_global_policy()
        yield
    finally:
        for key, value in original.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        reset_default_manager()
        reset_global_policy()


@contextmanager
def temporary_config_file(content: str):
    fd, path = tempfile.mkstemp(suffix=".yaml")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(textwrap.dedent(content).strip() + "\n")
        yield path
    finally:
        if os.path.exists(path):
            os.remove(path)


def resolved_backend_name(op_name: str) -> str:
    impl = resolve_op(op_name)
    return getattr(impl, "__self__", None).__class__.__name__


def make_impl(
    *,
    op_name: str,
    impl_id: str,
    kind: BackendImplKind,
    fn,
    vendor=None,
    priority=100,
    is_available=lambda: True,
):
    return OpImpl(
        op_name=op_name,
        impl_id=impl_id,
        kind=kind,
        fn=fn,
        is_available=is_available,
        vendor=vendor,
        priority=priority,
    )


class TestOOTDispatch(unittest.TestCase):
    def setUp(self) -> None:
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))

    def test_registry_bootstrap_registers_phase1_ops(self):
        with temporary_env(
            SGLANG_OOT_ENABLED="1",
            SGLANG_OOT_CONFIG=None,
            SGLANG_OOT_PLATFORM="default",
            USE_FLAGGEMS="0",
        ):
            manager = get_default_manager()
            manager.ensure_initialized()
            snapshot = manager.registry.snapshot()

            for op_name in ("silu_and_mul", "rms_norm", "rotary_embedding"):
                with self.subTest(op_name=op_name):
                    self.assertIn(op_name, snapshot.impls_by_op)
                    impl_ids = {impl.impl_id for impl in snapshot.impls_by_op[op_name]}
                    self.assertIn("reference.torch", impl_ids)

    def test_registry_bootstrap_registers_all_backend_ops_when_flaggems_enabled(self):
        with temporary_env(
            SGLANG_OOT_ENABLED="1",
            SGLANG_OOT_CONFIG=None,
            SGLANG_OOT_PLATFORM="cuda",
            USE_FLAGGEMS="1",
        ):
            with patch.object(FlagGemsBackend, "is_available", return_value=True), patch.object(
                CudaBackend, "is_available", return_value=True
            ):
                manager = get_default_manager()
                manager.ensure_initialized()
                snapshot = manager.registry.snapshot()

            expected_impl_ids = {
                "default.flagos",
                "reference.torch",
                "vendor.cuda",
            }
            for op_name in ("silu_and_mul", "rms_norm", "rotary_embedding"):
                with self.subTest(op_name=op_name):
                    self.assertIn(op_name, snapshot.impls_by_op)
                    impl_ids = {impl.impl_id for impl in snapshot.impls_by_op[op_name]}
                    self.assertTrue(expected_impl_ids.issubset(impl_ids))

    def test_registry_allows_same_impl_id_across_different_ops(self):
        with temporary_env(
            SGLANG_OOT_ENABLED="1",
            SGLANG_OOT_PLATFORM="default",
            USE_FLAGGEMS="0",
        ):
            manager = get_default_manager()
            manager.ensure_initialized()
            snapshot = manager.registry.snapshot()

            reference_ops = [
                op_name
                for op_name in ("silu_and_mul", "rms_norm", "rotary_embedding")
                if any(
                    impl.impl_id == "reference.torch"
                    for impl in snapshot.impls_by_op.get(op_name, [])
                )
            ]
            self.assertEqual(
                sorted(reference_ops),
                ["rms_norm", "rotary_embedding", "silu_and_mul"],
            )

    def test_vendor_backend_registration_failure_does_not_break_builtin_bootstrap(self):
        with temporary_env(
            SGLANG_OOT_ENABLED="1",
            SGLANG_OOT_PLATFORM="cuda",
            USE_FLAGGEMS="0",
        ):
            with patch(
                "sglang.srt.oot_dispatch.backends.importlib.import_module",
                side_effect=ImportError("mock vendor import failure"),
            ):
                manager = get_default_manager()
                manager.ensure_initialized()
                snapshot = manager.registry.snapshot()

            for op_name in ("silu_and_mul", "rms_norm", "rotary_embedding"):
                with self.subTest(op_name=op_name):
                    impl_ids = {impl.impl_id for impl in snapshot.impls_by_op[op_name]}
                    self.assertIn("reference.torch", impl_ids)
                    self.assertNotIn("vendor.cuda", impl_ids)

    def test_prefer_reference_resolves_reference_backend(self):
        with temporary_env(
            SGLANG_OOT_ENABLED="1",
            SGLANG_OOT_WHITELIST="silu_and_mul,rms_norm,rotary_embedding",
            SGLANG_OOT_PREFER="reference",
            SGLANG_OOT_PER_OP=(
                "silu_and_mul=reference;"
                "rms_norm=reference;"
                "rotary_embedding=reference"
            ),
            SGLANG_OOT_CONFIG=None,
            SGLANG_OOT_PLATFORM="default",
            USE_FLAGGEMS="0",
        ):
            expected = {
                "silu_and_mul": "ReferenceBackend",
                "rms_norm": "ReferenceBackend",
                "rotary_embedding": "ReferenceBackend",
            }
            for op_name, backend_name in expected.items():
                with self.subTest(op_name=op_name):
                    self.assertEqual(resolved_backend_name(op_name), backend_name)

    def test_prefer_default_resolves_flaggems_when_available(self):
        with temporary_env(
            SGLANG_OOT_ENABLED="1",
            SGLANG_OOT_WHITELIST="silu_and_mul,rms_norm,rotary_embedding",
            SGLANG_OOT_PREFER="default",
            SGLANG_OOT_CONFIG=None,
            SGLANG_OOT_PLATFORM="default",
            USE_FLAGGEMS="1",
        ):
            with patch.object(FlagGemsBackend, "is_available", return_value=True):
                for op_name in ("silu_and_mul", "rms_norm", "rotary_embedding"):
                    with self.subTest(op_name=op_name):
                        self.assertEqual(resolved_backend_name(op_name), "FlagGemsBackend")

    def test_prefer_vendor_resolves_vendor_when_available(self):
        with temporary_env(
            SGLANG_OOT_ENABLED="1",
            SGLANG_OOT_WHITELIST="silu_and_mul,rms_norm,rotary_embedding",
            SGLANG_OOT_PREFER="vendor",
            SGLANG_OOT_CONFIG=None,
            SGLANG_OOT_PLATFORM="cuda",
            USE_FLAGGEMS="0",
        ):
            with patch.object(CudaBackend, "is_available", return_value=True):
                for op_name in ("silu_and_mul", "rms_norm", "rotary_embedding"):
                    with self.subTest(op_name=op_name):
                        self.assertEqual(resolved_backend_name(op_name), "CudaBackend")

    def test_per_op_order_overrides_global_prefer(self):
        with temporary_env(
            SGLANG_OOT_ENABLED="1",
            SGLANG_OOT_WHITELIST="silu_and_mul,rms_norm,rotary_embedding",
            SGLANG_OOT_PREFER="reference",
            SGLANG_OOT_PER_OP="silu_and_mul=vendor:cuda|reference",
            SGLANG_OOT_PLATFORM="cuda",
            USE_FLAGGEMS="0",
        ):
            with patch.object(CudaBackend, "is_available", return_value=True):
                self.assertEqual(resolved_backend_name("silu_and_mul"), "CudaBackend")
                self.assertEqual(resolved_backend_name("rms_norm"), "ReferenceBackend")
                self.assertEqual(
                    resolved_backend_name("rotary_embedding"), "ReferenceBackend"
                )

    def test_deny_vendors_filters_vendor_candidates(self):
        with temporary_env(
            SGLANG_OOT_ENABLED="1",
            SGLANG_OOT_WHITELIST="silu_and_mul",
            SGLANG_OOT_PREFER="vendor",
            SGLANG_OOT_DENY_VENDORS="cuda",
            SGLANG_OOT_PLATFORM="cuda",
            USE_FLAGGEMS="0",
        ):
            with patch.object(CudaBackend, "is_available", return_value=True):
                self.assertEqual(resolved_backend_name("silu_and_mul"), "ReferenceBackend")

    def test_invalid_order_token_fails_instead_of_silent_priority_fallback(self):
        with temporary_env(
            SGLANG_OOT_ENABLED="1",
            SGLANG_OOT_WHITELIST="silu_and_mul",
            SGLANG_OOT_PREFER="reference",
            SGLANG_OOT_PER_OP="silu_and_mul=missing.backend",
            SGLANG_OOT_PLATFORM="default",
            USE_FLAGGEMS="0",
        ):
            with self.assertRaisesRegex(RuntimeError, "No implementation selected"):
                resolve_op("silu_and_mul")

    def test_call_uses_first_candidate_when_strict_disabled(self):
        first = Mock(return_value="first")
        second = Mock(return_value="second")
        manager = get_default_manager()
        candidates = [
            make_impl(
                op_name="silu_and_mul",
                impl_id="reference.torch",
                kind=BackendImplKind.REFERENCE,
                fn=first,
            ),
            make_impl(
                op_name="silu_and_mul",
                impl_id="vendor.cuda",
                kind=BackendImplKind.VENDOR,
                fn=second,
                vendor="cuda",
            ),
        ]
        with temporary_env(SGLANG_OOT_STRICT="0"):
            with patch.object(manager, "_resolve_candidates", return_value=candidates):
                result = manager.call("silu_and_mul", "x")
        self.assertEqual(result, "first")
        first.assert_called_once_with("x")
        second.assert_not_called()

    def test_call_does_not_fallback_when_strict_disabled(self):
        first = Mock(side_effect=RuntimeError("primary failed"))
        second = Mock(return_value="second")
        manager = get_default_manager()
        candidates = [
            make_impl(
                op_name="silu_and_mul",
                impl_id="reference.torch",
                kind=BackendImplKind.REFERENCE,
                fn=first,
            ),
            make_impl(
                op_name="silu_and_mul",
                impl_id="vendor.cuda",
                kind=BackendImplKind.VENDOR,
                fn=second,
                vendor="cuda",
            ),
        ]
        with temporary_env(SGLANG_OOT_STRICT="0"):
            with patch.object(manager, "_resolve_candidates", return_value=candidates):
                with self.assertRaisesRegex(RuntimeError, "primary failed"):
                    manager.call("silu_and_mul", "x")
        first.assert_called_once_with("x")
        second.assert_not_called()

    def test_call_fallbacks_when_strict_enabled(self):
        first = Mock(side_effect=RuntimeError("primary failed"))
        second = Mock(return_value="fallback")
        manager = get_default_manager()
        candidates = [
            make_impl(
                op_name="silu_and_mul",
                impl_id="default.flagos",
                kind=BackendImplKind.DEFAULT,
                fn=first,
                priority=150,
            ),
            make_impl(
                op_name="silu_and_mul",
                impl_id="reference.torch",
                kind=BackendImplKind.REFERENCE,
                fn=second,
            ),
        ]
        with temporary_env(SGLANG_OOT_STRICT="1"):
            with patch.object(manager, "_resolve_candidates", return_value=candidates):
                result = manager.call("silu_and_mul", "x")
        self.assertEqual(result, "fallback")
        first.assert_called_once_with("x")
        second.assert_called_once_with("x")

    def test_call_raises_when_all_candidates_fail_in_fallback_mode(self):
        first = Mock(side_effect=RuntimeError("first failed"))
        second = Mock(side_effect=RuntimeError("second failed"))
        manager = get_default_manager()
        candidates = [
            make_impl(
                op_name="silu_and_mul",
                impl_id="default.flagos",
                kind=BackendImplKind.DEFAULT,
                fn=first,
                priority=150,
            ),
            make_impl(
                op_name="silu_and_mul",
                impl_id="reference.torch",
                kind=BackendImplKind.REFERENCE,
                fn=second,
            ),
        ]
        with temporary_env(SGLANG_OOT_STRICT="1"):
            with patch.object(manager, "_resolve_candidates", return_value=candidates):
                with self.assertRaisesRegex(RuntimeError, "All implementations failed"):
                    manager.call("silu_and_mul", "x")
        first.assert_called_once_with("x")
        second.assert_called_once_with("x")

    def test_auto_platform_config_is_used_when_no_override(self):
        with temporary_env(
            SGLANG_OOT_CONFIG=None,
            SGLANG_OOT_PLATFORM=None,
            SGLANG_OOT_PREFER=None,
            SGLANG_OOT_PER_OP=None,
            SGLANG_OOT_ALLOW_VENDORS=None,
            SGLANG_OOT_DENY_VENDORS=None,
        ):
            policy = get_policy()
        self.assertEqual(policy.prefer, ("default", "vendor", "reference"))
        self.assertEqual(
            policy.order_for("silu_and_mul"),
            ["default", "vendor:cuda", "reference"],
        )

    def test_default_platform_config_is_used_when_platform_is_explicit_default(self):
        with temporary_env(
            SGLANG_OOT_CONFIG=None,
            SGLANG_OOT_PLATFORM="default",
            SGLANG_OOT_PREFER=None,
            SGLANG_OOT_PER_OP=None,
            SGLANG_OOT_ALLOW_VENDORS=None,
            SGLANG_OOT_DENY_VENDORS=None,
        ):
            policy = get_policy()
        self.assertEqual(policy.prefer, ("default", "vendor", "reference"))
        self.assertEqual(
            policy.order_for("silu_and_mul"),
            ["default", "vendor", "reference"],
        )

    def test_platform_config_is_selected_by_platform_override(self):
        with temporary_env(
            SGLANG_OOT_CONFIG=None,
            SGLANG_OOT_PLATFORM="cuda",
            SGLANG_OOT_PREFER=None,
            SGLANG_OOT_PER_OP=None,
            SGLANG_OOT_ALLOW_VENDORS=None,
            SGLANG_OOT_DENY_VENDORS=None,
        ):
            policy = get_policy()
        self.assertEqual(policy.allow_vendors, frozenset({"cuda"}))
        self.assertEqual(
            policy.order_for("silu_and_mul"),
            ["default", "vendor:cuda", "reference"],
        )

    def test_env_overrides_platform_default_when_no_user_config(self):
        with temporary_env(
            SGLANG_OOT_CONFIG=None,
            SGLANG_OOT_PLATFORM="default",
            SGLANG_OOT_PREFER="reference",
            SGLANG_OOT_PER_OP=None,
            SGLANG_OOT_ALLOW_VENDORS=None,
            SGLANG_OOT_DENY_VENDORS=None,
        ):
            policy = get_policy()
        self.assertEqual(policy.prefer, ("reference", "default", "vendor"))

    def test_user_config_completely_overrides_env_vars(self):
        with temporary_config_file(
            """
            prefer: reference
            strict: false
            allow_vendors: []
            deny_vendors: [cuda]
            op_backends:
              silu_and_mul: [reference]
            """
        ) as config_path:
            with temporary_env(
                SGLANG_OOT_CONFIG=config_path,
                SGLANG_OOT_PLATFORM="cuda",
                SGLANG_OOT_PREFER="vendor",
                SGLANG_OOT_STRICT="1",
                SGLANG_OOT_PER_OP="silu_and_mul=vendor:cuda|reference",
                SGLANG_OOT_ALLOW_VENDORS="cuda",
                SGLANG_OOT_DENY_VENDORS=None,
            ):
                policy = get_policy()

        self.assertEqual(policy.prefer, ("reference", "default", "vendor"))
        self.assertFalse(policy.strict)
        self.assertEqual(policy.deny_vendors, frozenset({"cuda"}))
        self.assertEqual(policy.allow_vendors, None)
        self.assertEqual(policy.order_for("silu_and_mul"), ["reference"])

    def test_config_op_backends_override_global_prefer(self):
        with temporary_config_file(
            """
            prefer: reference
            strict: false
            allow_vendors: [cuda]
            deny_vendors: []
            op_backends:
              silu_and_mul: [vendor:cuda, reference]
            """
        ) as config_path:
            with temporary_env(
                SGLANG_OOT_CONFIG=config_path,
                SGLANG_OOT_PLATFORM="cuda",
                SGLANG_OOT_PREFER=None,
                SGLANG_OOT_PER_OP=None,
                SGLANG_OOT_ALLOW_VENDORS=None,
                SGLANG_OOT_DENY_VENDORS=None,
            ):
                policy = get_policy()

        self.assertEqual(policy.prefer, ("reference", "default", "vendor"))
        self.assertEqual(policy.order_for("silu_and_mul"), ["vendor:cuda", "reference"])
        self.assertEqual(policy.order_for("rms_norm"), ["reference", "default", "vendor"])

    def test_policy_context_overrides_resolution_temporarily(self):
        with temporary_env(
            SGLANG_OOT_ENABLED="1",
            SGLANG_OOT_WHITELIST="silu_and_mul",
            SGLANG_OOT_PREFER="reference",
            SGLANG_OOT_PER_OP="silu_and_mul=reference",
            SGLANG_OOT_PLATFORM="cuda",
            USE_FLAGGEMS="0",
        ):
            override_policy = SelectionPolicy.create(
                prefer=["vendor", "default", "reference"],
                strict=False,
                per_op_order={"silu_and_mul": ["vendor:cuda", "reference"]},
                deny_vendors=None,
                allow_vendors=frozenset({"cuda"}),
            )
            with patch.object(CudaBackend, "is_available", return_value=True):
                self.assertEqual(resolved_backend_name("silu_and_mul"), "ReferenceBackend")
                with policy_context(override_policy):
                    self.assertEqual(resolved_backend_name("silu_and_mul"), "CudaBackend")
                self.assertEqual(resolved_backend_name("silu_and_mul"), "ReferenceBackend")

    def test_set_global_policy_and_reset_global_policy(self):
        with temporary_env(
            SGLANG_OOT_ENABLED="1",
            SGLANG_OOT_WHITELIST="silu_and_mul",
            SGLANG_OOT_PREFER="reference",
            SGLANG_OOT_PER_OP="silu_and_mul=reference",
            SGLANG_OOT_PLATFORM="cuda",
            USE_FLAGGEMS="0",
        ):
            override_policy = SelectionPolicy.create(
                prefer=["vendor", "default", "reference"],
                strict=False,
                per_op_order={"silu_and_mul": ["vendor:cuda", "reference"]},
                deny_vendors=None,
                allow_vendors=frozenset({"cuda"}),
            )
            with patch.object(CudaBackend, "is_available", return_value=True):
                self.assertEqual(resolved_backend_name("silu_and_mul"), "ReferenceBackend")
                set_global_policy(override_policy)
                reset_default_manager()
                self.assertEqual(resolved_backend_name("silu_and_mul"), "CudaBackend")
                reset_global_policy()
                reset_default_manager()
                self.assertEqual(resolved_backend_name("silu_and_mul"), "ReferenceBackend")

    def test_policy_epoch_bumps_for_context_and_global_policy_changes(self):
        with temporary_env():
            epoch_before = get_policy_epoch()
            with with_preference("reference"):
                epoch_during = get_policy_epoch()
                self.assertGreater(epoch_during, epoch_before)
            epoch_after_context = get_policy_epoch()
            self.assertGreater(epoch_after_context, epoch_during)

            set_global_policy(
                SelectionPolicy.create(
                    prefer=["reference", "default", "vendor"],
                    strict=False,
                    per_op_order={},
                    deny_vendors=None,
                    allow_vendors=None,
                )
            )
            epoch_after_global = get_policy_epoch()
            self.assertGreater(epoch_after_global, epoch_after_context)

    def test_op_config_overrides_env_per_op(self):
        fd, json_path = tempfile.mkstemp(suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write('{"silu_and_mul": "reference"}')

            with temporary_env(
                SGLANG_OOT_CONFIG=None,
                SGLANG_OOT_PLATFORM="cuda",
                SGLANG_OOT_PREFER="vendor",
                SGLANG_OOT_PER_OP="silu_and_mul=vendor:cuda|reference",
                SGLANG_OOT_OP_CONFIG=json_path,
            ):
                policy = get_policy()
        finally:
            if os.path.exists(json_path):
                os.remove(json_path)

        self.assertEqual(policy.order_for("silu_and_mul"), ["reference"])


if __name__ == "__main__":
    unittest.main()
