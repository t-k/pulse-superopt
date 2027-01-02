PYTHON ?= python3
CLANG ?= /opt/homebrew/opt/llvm@22/bin/clang
PULSE_EQUIV_ROOT ?= /Users/tk/work/pulse-equiv
CPU ?= apple-m5

.PHONY: doctor typecheck mutation verify-pict verify-tla verify-formal test spike-prove spike-bench spike clean

typecheck:
	uvx ty check

mutation:
	tmtpy analyze pulse_opt/r1_refine.py pulse_opt/k2_store.py pulse_opt/tv_validate.py --test test/test_unit_pure.py -j 4 --timeout-as-killed --copy-exclude docs.local --copy-exclude benchmarks --copy-exclude build

doctor:
	$(PYTHON) scripts/doctor.py

verify-pict:
	mkdir -p build/pict
	pict verification/pict/bundle_tamper.pict /e:verification/pict/bundle_tamper.seed.tsv > build/pict/bundle_tamper.tsv
	pict-check verification/pict/bundle_tamper.pict verification/pict/bundle_tamper.seed.tsv build/pict/bundle_tamper.tsv
	pict verification/pict/g1_synth.pict /e:verification/pict/g1_synth.seed.tsv > build/pict/g1_synth.tsv
	pict-check verification/pict/g1_synth.pict verification/pict/g1_synth.seed.tsv build/pict/g1_synth.tsv
	pict verification/pict/pal_contract.pict /e:verification/pict/pal_contract.seed.tsv > build/pict/pal_contract.tsv
	pict-check verification/pict/pal_contract.pict verification/pict/pal_contract.seed.tsv build/pict/pal_contract.tsv
	pict verification/pict/xarch_refine.pict /e:verification/pict/xarch_refine.seed.tsv > build/pict/xarch_refine.tsv
	pict-check verification/pict/xarch_refine.pict verification/pict/xarch_refine.seed.tsv build/pict/xarch_refine.tsv
	pict verification/pict/k2_pareto.pict /e:verification/pict/k2_pareto.seed.tsv > build/pict/k2_pareto.tsv
	pict-check verification/pict/k2_pareto.pict verification/pict/k2_pareto.seed.tsv build/pict/k2_pareto.tsv
	pict verification/pict/egraph_cegis.pict /e:verification/pict/egraph_cegis.seed.tsv > build/pict/egraph_cegis.tsv
	pict-check verification/pict/egraph_cegis.pict verification/pict/egraph_cegis.seed.tsv build/pict/egraph_cegis.tsv
	pict verification/pict/build_avx512.pict /e:verification/pict/build_avx512.seed.tsv > build/pict/build_avx512.tsv
	pict-check verification/pict/build_avx512.pict verification/pict/build_avx512.seed.tsv build/pict/build_avx512.tsv
	pict verification/pict/r1_refine.pict /e:verification/pict/r1_refine.seed.tsv > build/pict/r1_refine.tsv
	pict-check verification/pict/r1_refine.pict verification/pict/r1_refine.seed.tsv build/pict/r1_refine.tsv
	pict verification/pict/wrapper_inline.pict /e:verification/pict/wrapper_inline.seed.tsv > build/pict/wrapper_inline.tsv
	pict-check verification/pict/wrapper_inline.pict verification/pict/wrapper_inline.seed.tsv build/pict/wrapper_inline.tsv
	pict verification/pict/scan_span_diag.pict /e:verification/pict/scan_span_diag.seed.tsv > build/pict/scan_span_diag.tsv
	pict-check verification/pict/scan_span_diag.pict verification/pict/scan_span_diag.seed.tsv build/pict/scan_span_diag.tsv
	pict verification/pict/signed_wrap_synth.pict /e:verification/pict/signed_wrap_synth.seed.tsv > build/pict/signed_wrap_synth.tsv
	pict-check verification/pict/signed_wrap_synth.pict verification/pict/signed_wrap_synth.seed.tsv build/pict/signed_wrap_synth.tsv
	pict verification/pict/kernel_workflow.pict /e:verification/pict/kernel_workflow.seed.tsv > build/pict/kernel_workflow.tsv
	pict-check verification/pict/kernel_workflow.pict verification/pict/kernel_workflow.seed.tsv build/pict/kernel_workflow.tsv
	pict verification/pict/audit_soundness.pict /e:verification/pict/audit_soundness.seed.tsv > build/pict/audit_soundness.tsv
	pict-check verification/pict/audit_soundness.pict verification/pict/audit_soundness.seed.tsv build/pict/audit_soundness.tsv
	pict verification/pict/dogfood_v27.pict /e:verification/pict/dogfood_v27.seed.tsv > build/pict/dogfood_v27.tsv
	pict-check verification/pict/dogfood_v27.pict verification/pict/dogfood_v27.seed.tsv build/pict/dogfood_v27.tsv
	pict verification/pict/v29_crc_scan.pict /e:verification/pict/v29_crc_scan.seed.tsv > build/pict/v29_crc_scan.tsv
	pict-check verification/pict/v29_crc_scan.pict verification/pict/v29_crc_scan.seed.tsv build/pict/v29_crc_scan.tsv
	pict verification/pict/v30_top5.pict /e:verification/pict/v30_top5.seed.tsv > build/pict/v30_top5.tsv
	pict-check verification/pict/v30_top5.pict verification/pict/v30_top5.seed.tsv build/pict/v30_top5.tsv
	pict verification/pict/v31_ab_expansion.pict /e:verification/pict/v31_ab_expansion.seed.tsv > build/pict/v31_ab_expansion.tsv
	pict-check verification/pict/v31_ab_expansion.pict verification/pict/v31_ab_expansion.seed.tsv build/pict/v31_ab_expansion.tsv
	pict verification/pict/v32_expansion.pict /e:verification/pict/v32_expansion.seed.tsv > build/pict/v32_expansion.tsv
	pict-check verification/pict/v32_expansion.pict verification/pict/v32_expansion.seed.tsv build/pict/v32_expansion.tsv

verify-tla:
	mkdir -p build/tla
	tla2tools -metadir build/tla -config verification/tla/CarrySpan.cfg verification/tla/CarrySpan.tla
	! tla2tools -metadir build/tla -config verification/tla/CarrySpan_Broken.cfg verification/tla/CarrySpan.tla > build/tla/neg_carry.log 2>&1
	grep -q "Invariant Consistent is violated" build/tla/neg_carry.log
	tla2tools -metadir build/tla -config verification/tla/BundlePublish.cfg verification/tla/BundlePublish.tla
	! tla2tools -metadir build/tla -config verification/tla/BundlePublish_Broken_StaleChecker.cfg verification/tla/BundlePublish.tla > build/tla/neg_stale.log 2>&1
	grep -q "Invariant SafetyNoUnverifiedAccept is violated" build/tla/neg_stale.log
	! tla2tools -metadir build/tla -config verification/tla/BundlePublish_Broken_ContextDrift.cfg verification/tla/BundlePublish.tla > build/tla/neg_drift.log 2>&1
	grep -q "Invariant SafetyNoUnverifiedAccept is violated" build/tla/neg_drift.log
	! tla2tools -metadir build/tla -config verification/tla/BundlePublish_Broken_CachedOnlyTVBypass.cfg verification/tla/BundlePublish.tla > build/tla/neg_tv_bypass.log 2>&1
	grep -q "Invariant SafetyNoUnverifiedAccept is violated" build/tla/neg_tv_bypass.log
	! tla2tools -metadir build/tla -config verification/tla/BundlePublish_Broken_TVContextDrift.cfg verification/tla/BundlePublish.tla > build/tla/neg_tv_ctx.log 2>&1
	grep -q "Invariant SafetyNoUnverifiedAccept is violated" build/tla/neg_tv_ctx.log
	! tla2tools -metadir build/tla -config verification/tla/BundlePublish_Broken_StaleTVVersion.cfg verification/tla/BundlePublish.tla > build/tla/neg_tv_version.log 2>&1
	grep -q "Invariant SafetyNoUnverifiedAccept is violated" build/tla/neg_tv_version.log
	tla2tools -metadir build/tla -config verification/tla/BundlePublish_Faults.cfg verification/tla/BundlePublish.tla
	! tla2tools -metadir build/tla -config verification/tla/BundlePublish_Broken_Index.cfg verification/tla/BundlePublish.tla > build/tla/Broken_Index.log 2>&1
	grep -q "Invariant IndexIntact is violated" build/tla/Broken_Index.log
	! tla2tools -metadir build/tla -config verification/tla/BundlePublish_Broken_Replay.cfg verification/tla/BundlePublish.tla > build/tla/Broken_Replay.log 2>&1
	grep -q "Invariant ReplayRequired is violated" build/tla/Broken_Replay.log

verify-formal: verify-pict verify-tla

test: doctor verify-formal
	$(PYTHON) scripts/check_test_registry.py
	$(PYTHON) test/test_bundle_replay.py
	$(PYTHON) test/test_footprint.py
	$(PYTHON) test/test_inspect.py
	$(PYTHON) test/test_g1_suggest.py
	$(PYTHON) test/test_pal_contract.py
	$(PYTHON) test/test_precond_opt.py
	$(PYTHON) test/test_span_phase2.py
	$(PYTHON) test/test_xarch_phase3.py
	$(PYTHON) test/test_k2_phase4.py
	$(PYTHON) test/test_egraph_cegis.py
	$(PYTHON) test/test_build_and_avx512.py
	$(PYTHON) test/test_r1_refine.py
	$(PYTHON) test/test_unit_pure.py
	$(PYTHON) test/test_dot_verify.py
	$(PYTHON) test/test_v02_features.py
	$(PYTHON) test/test_v03_replay_reprove.py
	$(PYTHON) test/test_v03_lut_avx2.py
	$(PYTHON) test/test_v03_span_general.py
	$(PYTHON) test/test_v03_build_upgrade.py
	$(PYTHON) test/test_v03_k2_rewrite.py
	$(PYTHON) test/test_v04_carbon_features.py
	$(PYTHON) test/test_v04_carbon_part2.py
	$(PYTHON) test/test_v05_astra_features.py
	$(PYTHON) test/test_v06_polish_and_issues.py
	$(PYTHON) test/test_v07_reductions_and_transforms.py
	$(PYTHON) test/test_v08_frontier.py
	$(PYTHON) test/test_v10_pillars.py
	$(PYTHON) test/test_v20_frontier.py
	$(PYTHON) test/test_v21_evidence.py
	$(PYTHON) test/test_audit_soundness.py
	$(PYTHON) test/test_span_soundness.py
	$(PYTHON) test/test_scan_ast.py
	$(PYTHON) test/test_v27_build_soundness.py
	$(PYTHON) test/test_v27_scan_extract.py
	$(PYTHON) test/test_v27_span_rust.py
	$(PYTHON) test/test_v27_toolchain_cli_misc.py
	$(PYTHON) test/test_v29_crc_and_scan.py
	$(PYTHON) test/test_v30_mustfix.py
	$(PYTHON) test/test_v30_mustfix_and_top1.py
	$(PYTHON) test/test_v30_top2_span_fastpath.py
	$(PYTHON) test/test_v30_top3_partial_fusion.py
	$(PYTHON) test/test_v30_top4_twobuf.py
	$(PYTHON) test/test_v30_top5_pipeline.py
	$(PYTHON) test/test_v31_multibyte_subseq.py
	$(PYTHON) test/test_v31_codec_compact.py
	$(PYTHON) test/test_v31_algebra_and_precond.py
	$(PYTHON) test/test_v31_span_multiloop.py
	$(PYTHON) test/test_v31_build_rust_asm.py
	$(PYTHON) test/test_v32_asm_ccmp.py
	$(PYTHON) test/test_v32_coverage_boost.py
	$(PYTHON) test/test_v32_build_cpp_verify.py
	$(PYTHON) test/test_v32_f64_ct_callsite.py

spike-prove: doctor
	$(PYTHON) scripts/spike_prove.py --clang $(CLANG) --cpu $(CPU) --pulse-equiv $(PULSE_EQUIV_ROOT)

spike-bench: doctor
	$(PYTHON) scripts/spike_bench.py --clang $(CLANG) --cpu $(CPU)

spike: spike-prove spike-bench

clean:
	rm -rf build/
